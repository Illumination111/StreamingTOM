"""Model-specific parts of the five forks' common streaming protocol."""
import importlib
import math
import time
from types import SimpleNamespace

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoProcessor, AutoTokenizer
from transformers.cache_utils import DynamicCache


def load_backbone(base, config, kind):
    from biocache_adapt.qwen_policy import Policy

    options = dict(local_files_only=True,
                   dtype=torch.float32 if config.device == 'cpu' else torch.bfloat16)
    path = config.model_path
    if kind == 'internvl_chat':
        model = AutoModel.from_pretrained(path, trust_remote_code=True, use_flash_attn=False, **options)
        processor = SimpleNamespace(
            tokenizer=AutoTokenizer.from_pretrained(path, local_files_only=True),
            image_processor=AutoImageProcessor.from_pretrained(path, local_files_only=True))
    else:
        import transformers
        names = {'smolvlm': 'SmolVLMForConditionalGeneration',
                 'qwen3_vl': 'Qwen3VLForConditionalGeneration',
                 'qwen3_5': 'Qwen3_5ForConditionalGeneration'}
        if kind not in names:
            raise ValueError(f'Unsupported stream backbone {kind}')
        if kind == 'qwen3_5' and transformers.__version__ != '5.3.0':
            raise ValueError('Qwen3.5 hybrid cache requires transformers==5.3.0')
        model = getattr(transformers, names[kind]).from_pretrained(path, attn_implementation='sdpa', **options)
        if kind == 'smolvlm':
            processor = SimpleNamespace(
                tokenizer=AutoTokenizer.from_pretrained(path, local_files_only=True),
                image_processor=AutoImageProcessor.from_pretrained(path, local_files_only=True))
        else:
            processor = AutoProcessor.from_pretrained(path, local_files_only=True)

    class Adapter(BackboneStream, base):
        pass

    return Adapter(model.to(config.device), processor, config, Policy(config))


class BackboneStream:
    def __init__(self, model, processor, config, policy):
        self.config, self.processor, self.policy = config, processor, policy
        self.model = model.eval().requires_grad_(False)
        self.kind = model.config.model_type
        if self.kind == 'internvl_chat':
            self.text_model = model.language_model.model
            self.output_head = model.language_model.lm_head
        else:
            self.text_model = model.model.text_model if self.kind == 'smolvlm' else model.model.language_model
            self.output_head = model.lm_head
        self.embedding = self.text_model.get_input_embeddings()
        self.policy.name = self.policy.name.split('/')[0] + '/' + self.kind
        self.stream_id = None
        self._capture = False
        self._queries = {}
        self._hooks = []
        self.dense_layers = []
        self.linear_forwards = []
        for i, layer in enumerate(self.text_model.layers):
            if hasattr(layer, 'self_attn'):
                self.dense_layers.append(i)
                self._hooks.append(layer.self_attn.register_forward_pre_hook(self._observe_query, with_kwargs=True))
            elif self.kind == 'qwen3_5':
                self.linear_forwards.append((layer.linear_attn, layer.linear_attn.forward))
                enable_linear_continuation(layer.linear_attn)
        self.reset()

    def dispose(self):
        super().dispose()
        for layer, original in self.linear_forwards:
            layer.forward = original
        self.linear_forwards.clear()

    def _init_prompt(self):
        prefix = '<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<|vision_start|>'
        if self.kind == 'smolvlm':
            prefix = '<|im_start|>User:<fake_token_around_image><global-img>'
        elif self.kind == 'internvl_chat':
            conv = self.model.conv_template.copy()
            conv.system_message = self.model.system_message
            conv.append_message(conv.roles[0], '<img>')
            conv.append_message(conv.roles[1], None)
            prefix = conv.get_prompt().split('<img>', 1)[0] + '<img>'
        ids = self.processor.tokenizer(prefix, return_tensors='pt', add_special_tokens=False).input_ids.to(self.device)
        pos = torch.arange(ids.shape[-1], device=self.device).view(1, 1, -1).expand(3, 1, -1)
        self.system_cache = self.forward(self.embedding(ids), DynamicCache(), pos).past_key_values
        self.next_position = self.video_origin = ids.shape[-1]
        self.policy.initialize(self)
        self._initialized = True

    def _question_prompt(self, prompt):
        if self.kind == 'smolvlm':
            history = ''.join(f"<end_of_utterance>\n{e['role'].capitalize()}: {e['content']}"
                              for e in self.dialogue_events)
            return ('<fake_token_around_image>' + history +
                    ('<end_of_utterance>\nUser: ' if history else ' ') + prompt + '<end_of_utterance>\nAssistant:')
        query = super()._question_prompt(prompt)
        if self.kind == 'internvl_chat':
            return query.replace('<|vision_end|>', '</img>', 1)
        if self.kind == 'qwen3_5':
            # Use the checkpoint's non-thinking assistant prefix for short options.
            return query + '<think>\n\n</think>\n\n'
        return query

    @torch.inference_mode()
    def _prepare_pair(self, frames):
        from biocache_adapt.qwen_stream import storage_report
        start = time.perf_counter()
        images = [Image.fromarray(f) for _, f in frames]
        if images[0].size != images[1].size:
            raise ValueError('a video must keep a constant decoded frame size')
        if self.kind in ('smolvlm', 'internvl_chat'):
            if frames[0][0] == frames[1][0]:
                images = images[:1]
            if self.kind == 'smolvlm':
                # Square, single-tile frames match the connector's square pixel shuffle.
                side = min(self.model.config.vision_config.image_size, math.isqrt(self.config.max_pixels))
                unit = self.model.config.vision_config.patch_size * self.model.config.scale_factor
                side = side // unit * unit
                if not side:
                    raise ValueError(f'max_pixels must fit a {unit}x{unit} tile')
                images = [im.resize((side, side), Image.Resampling.BICUBIC) for im in images]
                pixels = self.processor.image_processor(images=[images], do_resize=False, do_image_splitting=False,
                                                        do_pad=False, return_tensors='pt').pixel_values
                pixels = pixels.to(self.device, self.model.dtype)
                features = self.model.model.get_image_features(pixels)
            else:
                pixels = self.processor.image_processor(images, return_tensors='pt').pixel_values.to(self.device, self.model.dtype)
                features = self.model.extract_feature(pixels)
            features = features.flatten(0, 1).unsqueeze(0)
            pos = torch.arange(self.next_position, self.next_position + features.shape[1], device=self.device)
            pos = pos.view(1, 1, -1).expand(3, 1, -1)
            grid = None
        else:
            cfg = self.model.config.vision_config
            unit = cfg.patch_size * cfg.spatial_merge_size
            width, height = images[0].size
            scale = min(1., math.sqrt(self.config.max_pixels / (width * height)))
            size = tuple(max(unit, int(n * scale) // unit * unit) for n in (width, height))
            if math.prod(size) > self.config.max_pixels:
                raise ValueError('max_pixels too small for this aspect ratio')
            images = [im.resize(size, Image.Resampling.BICUBIC) for im in images]
            batch = self.processor.video_processor(videos=[images], do_resize=False, do_sample_frames=False, return_tensors='pt')
            pixels = batch.pixel_values_videos.to(self.device, self.model.dtype)
            grid = batch.video_grid_thw.to(self.device)
            visual = self.model.model.get_video_features(pixels, grid)
            if self.kind == 'qwen3_vl':
                pooled, deep = visual
                features = torch.cat([torch.cat(pooled), *deep], dim=-1).unsqueeze(0)
            else:
                features = torch.cat(visual.pooler_output).unsqueeze(0)
            t, h, w = grid[0].tolist()
            axes = [torch.arange(n, device=self.device) for n in (t, h // cfg.spatial_merge_size, w // cfg.spatial_merge_size)]
            pos = torch.stack(torch.meshgrid(*axes, indexing='ij')).reshape(3, 1, -1) + self.next_position
        self.timings['vision'] += time.perf_counter() - start
        report = storage_report([pixels, features, pos, grid])
        self._workspace_peaks['prepared_vision_tensors'] = max(self._workspace_peaks['prepared_vision_tensors'],
                                                               report['cpu'] + report['cuda'])
        return features, pos, grid

    def _observe_query(self, module, args, kwargs):
        cache = kwargs.get('past_key_values')
        i = self.dense_layers.index(module.layer_idx)
        selecting = hasattr(cache, 'stream_selector') and i not in cache.stream_selected
        if not selecting and not self._capture:
            return
        hidden = kwargs.get('hidden_states', args[0] if args else None)
        dim = module.head_dim
        q = module.q_proj(hidden)
        if self.kind == 'qwen3_5':
            q = q.unflatten(-1, (-1, 2 * dim))[..., :dim]
        else:
            q = q.unflatten(-1, (-1, dim))
        if hasattr(module, 'q_norm'):
            q = module.q_norm(q)
        q = q.transpose(1, 2)
        native = importlib.import_module(type(module).__module__)
        q, _ = native.apply_rotary_pos_emb(q, q, *kwargs['position_embeddings'])
        self._queries[i] = q[:, :, -32:].detach()
        if selecting:
            k, v = cache.stream_selector(i, q)
            if cache.stream_extra_tail is not None:
                tail = cache.stream_extra_tail.layers[i]
                k, v = torch.cat((k, tail.keys), 2), torch.cat((v, tail.values), 2)
            if self.kind == 'qwen3_5':
                cache.key_cache[module.layer_idx], cache.value_cache[module.layer_idx] = k, v
            else:
                cache.layers[i].keys, cache.layers[i].values = k, v
            cache.stream_selected.add(i)
            n = hidden.shape[1]
            mask = hidden.new_zeros(1, 1, n, k.shape[2] + n)
            mask[..., -n:] = hidden.new_full((n, n), torch.finfo(hidden.dtype).min).triu(1)
            kwargs['attention_mask'] = mask
            return args, kwargs

    @torch.inference_mode()
    def forward(self, embeddings, cache, positions, capture=False, attentions=False):
        from biocache_adapt.qwen_stream import cache_from
        self._queries.clear()
        self._capture = capture
        kwargs = {}
        if self.kind in ('internvl_chat', 'smolvlm'):
            positions = positions[0]
        elif self.kind == 'qwen3_vl' and embeddings.shape[-1] != self.embedding.embedding_dim:
            embeddings, *deep = embeddings.split(self.embedding.embedding_dim, dim=-1)
            kwargs.update(visual_pos_masks=torch.ones(embeddings.shape[:2], device=self.device, dtype=torch.bool),
                          deepstack_visual_embeds=[x.squeeze(0) for x in deep])

        native = cache
        if self.kind == 'qwen3_5':
            from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DynamicCache
            native = Qwen3_5DynamicCache(self.text_model.config)
            for i, layer in zip(self.dense_layers, cache.layers):
                native.key_cache[i], native.value_cache[i] = layer.keys, layer.values
            if hasattr(cache, 'linear_state'):
                conv, recurrent = cache.linear_state
                native.conv_states = [x.clone() if x is not None else None for x in conv]
                native.recurrent_states = [x.clone() if x is not None else None for x in recurrent]
            if hasattr(cache, 'stream_selector'):
                for key in ('stream_selector', 'stream_selected', 'stream_extra_tail'):
                    setattr(native, key, getattr(cache, key))

        cfg = self.text_model.config
        previous = cfg._attn_implementation
        if attentions:
            cfg._attn_implementation = 'eager'
        try:
            output = self.text_model(inputs_embeds=embeddings, past_key_values=native, position_ids=positions,
                                     use_cache=True, output_attentions=attentions, return_dict=True, **kwargs)
        finally:
            cfg._attn_implementation = previous
            self._capture = False
        if self.kind == 'qwen3_5':
            dense = cache_from([(native.key_cache[i], native.value_cache[i]) for i in self.dense_layers])
            dense.linear_state = (native.conv_states, native.recurrent_states)
            output.past_key_values = dense
        return output

    def vision_hook(self, policy):
        if self.kind == 'smolvlm':
            attn = self.model.model.vision_model.encoder.layers[-1].self_attn
        elif self.kind == 'internvl_chat':
            attn = self.model.vision_model.encoder.layers[-1].attn
        else:
            attn = self.model.model.visual.blocks[-1].attn

        def observe(module, args, kwargs):
            hidden = kwargs.get('hidden_states', args[0] if args else None)
            heads = module.num_heads
            if self.kind in ('qwen3_vl', 'qwen3_5'):
                q, k, _ = module.qkv(hidden).reshape(-1, 3, heads, module.head_dim).unbind(1)
                native = importlib.import_module(type(module).__module__)
                q, k = native.apply_rotary_pos_emb_vision(q, k, *kwargs['position_embeddings'])
                q, k = q.transpose(0, 1), k.transpose(0, 1)
                scores = incoming_attention(q, k)
                merge = self.model.config.vision_config.spatial_merge_size
                policy._vision_scores = scores.reshape(-1, merge**2).mean(-1)
            else:
                if self.kind == 'smolvlm':
                    q, k = (proj(hidden).unflatten(-1, (heads, -1)).transpose(1, 2)
                            for proj in (module.q_proj, module.k_proj))
                    merge = self.model.config.scale_factor
                else:
                    q, k, _ = module.qkv(hidden).reshape(*hidden.shape[:2], 3, heads, -1).permute(2, 0, 3, 1, 4)
                    merge = round(1 / self.model.downsample_ratio)
                scores = incoming_attention(q, k)
                if self.kind == 'internvl_chat':
                    scores = scores[:, 1:]
                side = math.isqrt(scores.shape[-1])
                policy._vision_scores = scores.reshape(-1, side // merge, merge, side // merge, merge).mean((2, 4))
        return attn.register_forward_pre_hook(observe, with_kwargs=True)


def incoming_attention(q, k):
    """Mean incoming softmax probability over heads and queries, in bounded tiles."""
    scores = q.new_zeros((*q.shape[:-3], q.shape[-2]), dtype=torch.float32)
    key = k.float().transpose(-1, -2)
    for chunk in q.split(128, dim=-2):
        weights = (chunk.float() @ key * q.shape[-1]**-.5).softmax(-1)
        scores += weights.sum((-3, -2))
    return scores / (q.shape[-3] * q.shape[-2])


def enable_linear_continuation(layer):
    """5.3.0 only consumes cached Gated DeltaNet state in its single-token path."""
    original = layer.forward

    def forward(hidden_states, cache_params=None, cache_position=None, attention_mask=None, **kwargs):
        if cache_params is None or cache_params.conv_states[layer.layer_idx] is None or hidden_states.shape[1] == 1:
            return original(hidden_states, cache_params=cache_params, cache_position=cache_position,
                            attention_mask=attention_mask, **kwargs)
        pieces = []
        for i in range(hidden_states.shape[1]):
            mask = None if attention_mask is None else attention_mask[:, i:i+1]
            pieces.append(original(hidden_states[:, i:i+1], cache_params=cache_params,
                                   cache_position=cache_position[i:i+1], attention_mask=mask, **kwargs))
        return torch.cat(pieces, dim=1)
    layer.forward = forward
