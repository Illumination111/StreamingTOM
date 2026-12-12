"""CPU integration tests using real, randomly initialized tiny Qwen2.5-VL.

Exercises the native vision encoder and decoder, GQA/MRoPE, compression,
retrieval/quantization, repeated query isolation, and streaming tail handling.
No 7B weights or benchmark data are required.
"""
import json
import os
import unittest
from unittest.mock import patch

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
from streamingtom.modules.attention_processor import StreamingTOMAttentionProcessor
from streamingtom.modules.oqm import OQM
from .qwen_stream import QwenStreamAdapter, StreamConfig, limit_cpu, pairs, parse_answer, storage_report, retrieval_cache
from .streamingbench import load

MODEL = os.environ.get('QWEN_TEST_PROCESSOR', '/publicdata/model/Qwen2.5-VL-7B-Instruct')


def tensors(value):
    from transformers.cache_utils import DynamicCache
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, DynamicCache):
        yield from tensors(pairs(value))
    elif isinstance(value, dict):
        for child in value.values():
            yield from tensors(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from tensors(child)


def make_oqm(group_size=50, window=4800, prefix=15):
    return OQM({'oqm_retrieval_max_tokens': 12544, 'oqm_enable_quantization': True,
                'oqm_group_size': group_size, 'oqm_init_token_count': prefix,
                'oqm_sliding_window_size': window, 'oqm_quantization_bits': 4})


class OQMTests(unittest.TestCase):
    def test_strict_group_budget_at_real_boundary(self):
        selector = StreamingTOMAttentionProcessor(None, make_oqm())
        query = torch.tensor([0., 1.])
        keys = torch.stack((torch.ones(256), torch.arange(256) / 256), dim=1)

        def select(budget, group_keys=keys):
            return selector._select_top_k_groups(query, group_keys, budget, strict_budget=True).tolist()

        self.assertEqual(selector._select_top_k_groups(query, keys, 12544).tolist(), list(range(5, 256)))
        self.assertEqual(select(12544), list(range(6, 256)))
        self.assertEqual(select(12544 - 44), list(range(6, 256)))
        self.assertEqual(select(12544 - 45), list(range(7, 256)))
        self.assertEqual(select(12544, keys[:2]), [0, 1])
        self.assertEqual(select(12544, keys[:0]), [])
        self.assertEqual(select(49), [])
        self.assertEqual(select(0), [])

    def test_int4_group_order_constants_and_selective_kv(self):
        oqm = make_oqm(group_size=4, prefix=2)
        prefix = torch.tensor([100., 101.]).view(1, 1, 2, 1)
        oqm.store_system_prompt('video', 0, prefix, -prefix)
        groups = [torch.tensor(values).view(1, 1, 4, 1)
                  for values in ([0., 1., 14., 15.], [7.] * 4, [50., 52., 78., 80.])]
        for batch in (groups[0], torch.cat(groups[1:], 2)):
            oqm.store_kv_cache('video', 0, batch, -batch)
            oqm.store_token_keys_as_groups('video', 0, batch.flatten().unsqueeze(1))

        data = oqm.quantized_storage['video'][0]
        self.assertEqual(data['keys_packed'][0].flatten().tolist(), [0x10, 0xFE])
        self.assertEqual(data['keys_packed'][1].flatten().tolist(), [0, 0, 0x10, 0xFE])
        torch.testing.assert_close(data['keys_scales'][1].flatten(), torch.tensor([1e-8, 2.]), rtol=0, atol=0)
        self.assertEqual(data['keys_mins'][1].flatten().tolist(), [7., 50.])
        for indices in ([1], [0, 2], [0, 1, 2]):
            k, v = oqm.get_selective_kv('video', 0, torch.tensor(indices))
            expected = torch.cat([prefix, *(groups[i] for i in indices)], 2)
            torch.testing.assert_close(k, expected, rtol=0, atol=0)
            torch.testing.assert_close(v, -expected, rtol=0, atol=0)

    def test_streamingbench_config_and_legacy_defaults(self):
        legacy = StreamConfig()
        self.assertEqual((legacy.ctr_similarity_threshold, legacy.ctr_k, legacy.ctr_beta), (.8, 5, .6))
        self.assertFalse(legacy.strict_retrieval_budget)
        config = dict(ctr_similarity_threshold=.9, ctr_k=7, ctr_beta=.6, recent_tokens=4800,
                      strict_retrieval_budget=True, quant_bits=4, group_size=50,
                      retrieval_tokens=12544, retain_tokens=50)
        with patch.object(QwenStreamAdapter, 'load') as mock_load:
            load(model_path=MODEL, device='cpu', max_new_tokens=8, config=config)
        resolved = mock_load.call_args.args[0]
        for name, value in config.items():
            self.assertEqual(getattr(resolved, name), value)
        for name, value in [('ctr_k', 0), ('ctr_k', 1.5), ('ctr_similarity_threshold', 1.1),
                            ('ctr_beta', -1), ('strict_retrieval_budget', 'true')]:
            with self.subTest(field=name), self.assertRaises(ValueError):
                StreamConfig(**{name: value})


class NativeQwenTests(unittest.TestCase):
    def setUp(self):
        limit_cpu()
        torch.manual_seed(11)
        cfg = Qwen2_5_VLConfig(
            text_config={'vocab_size': 152064, 'hidden_size': 56, 'intermediate_size': 64,
                         'num_hidden_layers': 2, 'num_attention_heads': 7, 'num_key_value_heads': 1,
                         'max_position_embeddings': 8192, 'use_sliding_window': False,
                         'rope_scaling': {'type': 'mrope', 'mrope_section': [2, 1, 1]}},
            vision_config={'depth': 2, 'hidden_size': 32, 'intermediate_size': 64, 'num_heads': 4,
                           'out_hidden_size': 56, 'tokens_per_second': 2, 'patch_size': 14, 'spatial_merge_size': 2,
                           'temporal_patch_size': 2, 'fullatt_block_indexes': [1], 'window_size': 112},
            image_token_id=151655, video_token_id=151656,
            vision_start_token_id=151652, vision_end_token_id=151653)
        model = Qwen2_5_VLForConditionalGeneration(cfg)
        model.config.text_config._attn_implementation = 'sdpa'
        model.config.vision_config._attn_implementation = 'sdpa'
        model.generation_config.eos_token_id = [151643, 151645]
        processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True, min_pixels=784, max_pixels=12544)
        config = StreamConfig(device='cpu', max_pixels=12544, max_new_tokens=3, recent_tokens=16,
                              retain_tokens=4, group_size=4, retrieval_tokens=8,
                              short_pairs=1, long_pairs=2, granularities=(4, 8, 16),
                              keep_ratios=(.7, .5, .3), granularity_topks=(2, 1, 1))
        self.adapter = QwenStreamAdapter(model, processor, config)
        self.adapter.open_stream('native-integration')
        self.adapter.config.cache_tokens = self.adapter.system_cache.get_seq_length() + 48

    def tearDown(self):
        self.adapter.dispose()

    def test_stream_compress_retrieve_and_query_isolation(self):
        a = self.adapter
        for i in range(16):
            a.push_frames([(float(i), Image.new('RGB', (112, 112), (i*13 % 255, 40, 190)))])
        state = [t.clone() for t in tensors(a.persistent_state())]
        text1 = a.answer('What appears in the video?', query_time=15.)
        tokens1 = list(a.last_answer['token_ids'])
        text2 = a.answer('What appears in the video?', query_time=15.)
        self.assertEqual(tokens1, a.last_answer['token_ids'])
        self.assertEqual(text1, text2)
        after = list(tensors(a.persistent_state()))
        self.assertEqual(len(state), len(after))
        for before, now in zip(state, after):
            self.assertTrue(torch.equal(before, now), 'query mutated persistent tensor')
        self.assertTrue(all(not p.requires_grad for p in a.model.parameters()))
        self.assertLessEqual(len(__import__('os').sched_getaffinity(0)), 2)
        self.assertGreater(a.report()['persistent']['total'], 0)
        self.assertLess(a.report()['static_extra']['total'], 100000)
        if 'InfiniPot' in a.policy.name or 'LiveVLM' in a.policy.name:
            self.assertLessEqual(a.policy.cache.get_seq_length(), a.config.cache_tokens)
        if 'LiveVLM' in a.policy.name:
            self.assertTrue(any(t['available_chunks'] > t['selected_chunks'] > 0
                                for t in a.policy.selection_trace))
        if 'DSCache' in a.policy.name:
            self.assertGreater(a.policy.evictions, 0)
            self.assertEqual(len(a.policy.short), 1)
        if 'MuKV' in a.policy.name:
            self.assertTrue(all(len(x['keys']) > 0 for x in a.policy.store.kv_stores.values()))
        if 'StreamingTOM' in a.policy.name:
            self.assertTrue(a.policy.oqm.quantized_storage['stream'][0])
            self.assertTrue(a.policy.selection_trace)
        with self.assertRaises(ValueError):
            a.answer('Question before known history', query_time=3.)
        with self.assertRaises(ValueError):
            a.push_frames([(15., Image.new('RGB', (112, 112)))])
        a.push_frames([(16., Image.new('RGB', (112, 112)))])
        self.assertEqual(len(a.pending), 1)
        pending = a.pending[0]
        a.answer('Describe the last frame.', query_time=16.)
        self.assertIs(a.pending[0], pending)
        self.assertEqual(a.frames_seen, 17)
        report = a.close_stream()
        self.assertEqual(report['frames_seen'], 17)
        a.open_stream('second-video')
        self.assertEqual(a.frames_seen, 0)
        self.assertEqual(len(a.pending), 0)
        a.close_stream()
        print(json.dumps({'method': a.policy.name, 'validation': 'native tiny Qwen vision + decoder',
                          'persistent_bytes': report['persistent'], 'status': 'passed'}))

    def test_native_retrieval_mask_is_causal(self):
        a = self.adapter
        selected = []
        masks = []
        def select(i, q):
            selected.append((i, q.clone()))
            k, v = pairs(a.system_cache)[i]
            return k[:, :, :2].clone(), v[:, :, :2].clone()
        cache = retrieval_cache(a.system_cache, select)
        def inspect_mask(module, args, kwargs):
            masks.append(kwargs['attention_mask'].clone())
        handle = a.text_model.layers[-1].self_attn.register_forward_pre_hook(inspect_mask, with_kwargs=True)
        try:
            ids = torch.tensor([[50, 51, 52]], device=a.device)
            pos = torch.arange(a.next_position, a.next_position+3).view(1, 1, -1).expand(3, 1, -1)
            output = a.forward(a.embedding(ids), cache, pos)
        finally:
            handle.remove()
        self.assertEqual(len(selected), 2)
        self.assertEqual(output.past_key_values.get_seq_length(), 5)
        self.assertEqual(masks[0].shape, (1, 1, 3, 5))
        self.assertEqual(float(masks[0][0, 0, 0, 2]), 0.)
        self.assertLess(float(masks[0][0, 0, 0, 3]), -1e10)
        self.assertLess(float(masks[0][0, 0, 1, 4]), -1e10)
        self.assertTrue(torch.isfinite(output.last_hidden_state).all())

    def test_oqm_window_keeps_exact_suffix_for_partial_group(self):
        oqm = make_oqm(window=450)
        prefix = torch.ones(1, 1, 15, 2)
        oqm.store_system_prompt('video', 0, prefix, -prefix)
        start = 0
        for size in (200, 50, 50, 50, 50, 50):
            keys = torch.arange(start, start + size, dtype=torch.float32).view(1, 1, size, 1)
            keys = keys.expand(-1, -1, -1, 2).contiguous()
            oqm.store_kv_cache('video', 0, keys, -keys)
            start += size
        full = oqm.get_windowed_kv('video', 0)
        oqm.sliding_window_size = 392
        for window, history in zip(oqm.get_windowed_kv('video', 0), full):
            expected = torch.cat((history[:, :, :15], history[:, :, -392:]), dim=2)
            torch.testing.assert_close(window, expected, rtol=0, atol=0)

    def test_strict_query_budget_shares_tail_space_and_keeps_prefix_once(self):
        a = self.adapter
        a.config.strict_retrieval_budget = True
        a.config.retain_tokens = 3
        a.config.retrieval_tokens = 23
        snapshots = []

        def observe(module, args, kwargs):
            cache = kwargs['past_key_values']
            if hasattr(cache, 'stream_selector') and kwargs['hidden_states'].shape[1] > 1:
                snapshots.append(tuple(t.clone() for t in pairs(cache)[module.layer_idx]))

        handle = a.text_model.layers[0].self_attn.register_forward_pre_hook(observe, with_kwargs=True)
        try:
            a.answer('Is any history available?')
            self.assertEqual(a.policy.selection_trace, {0: [], 1: []})
            prefix = pairs(a.system_cache)[0]
            prefix_len = prefix[0].shape[2]
            for actual, expected in zip(snapshots.pop(), prefix):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

            for i in range(12):
                a.push_frames([(float(i), Image.new('RGB', (112, 112), (i * 13, 40, 190)))])
            self.assertEqual(a.policy.pending_features[0].shape[1], 2)
            a.answer('What appears in the video?')
            self.assertEqual(a.policy.selection_trace, {0: [0, 1, 2, 3], 1: [0, 1, 2, 3]})
            self.assertEqual(snapshots.pop()[0].shape[2], prefix_len + 16 + 2)

            a.push_frames([(12., Image.new('RGB', (112, 112)))])
            expected_state = [tensor.clone() for tensor in tensors(a.persistent_state())]
            a.answer('What appears in the video?')
            strict_selection = a.policy.selection_trace
            self.assertEqual(set(strict_selection), {0, 1})
            self.assertTrue(all(len(indices) == 1 for indices in strict_selection.values()))
            history = snapshots.pop()
            expected = a.policy.oqm.get_selective_kv('stream', 0, torch.tensor(strict_selection[0]))
            for actual, reference in zip(history, expected):
                self.assertEqual(actual.shape[2], prefix_len + 4 + 2 + 16)
                torch.testing.assert_close(actual[:, :, :prefix_len + 4], reference, rtol=0, atol=0)

            a.config.retrieval_tokens = 2
            a.answer('What appears in the video?')
            self.assertEqual(a.policy.selection_trace, {0: [], 1: []})
            for actual, prefix_tensor, full in zip(snapshots.pop(), prefix, history):
                torch.testing.assert_close(actual, torch.cat([prefix_tensor, full[:, :, -2:]], 2), rtol=0, atol=0)

            a.config.strict_retrieval_budget = False
            a.answer('What appears in the video?')
            self.assertEqual(a.policy.selection_trace, strict_selection)
            for actual, strict_result in zip(snapshots.pop(), history):
                torch.testing.assert_close(actual, strict_result, rtol=0, atol=0)
            self.assertEqual(len(a.pending), 1)
            self.assertEqual(len(expected_state), len(list(tensors(a.persistent_state()))))
            for before, after in zip(expected_state, tensors(a.persistent_state())):
                torch.testing.assert_close(before, after, rtol=0, atol=0)
        finally:
            handle.remove()

    def test_ctr_options_and_grid_reset_for_same_token_count(self):
        a = self.adapter
        a.config.ctr_similarity_threshold = .9
        a.config.ctr_k = 7
        a.config.ctr_beta = .5
        a.reset()
        ctr = a.policy.ctr
        self.assertEqual((ctr.similarity_threshold, ctr.k, ctr.beta), (.9, 7, .5))
        original_classify = ctr._classify_tokens
        states = []

        def classify(metric, state):
            states.append((metric.shape[1], 'last_frame_tokens' in state))
            return original_classify(metric, state)

        with patch.object(ctr, '_classify_tokens', side_effect=classify):
            for i, size in enumerate([(112, 84)] * 4 + [(84, 112)] * 2):
                a.push_frames([(float(i), Image.new('RGB', size))])
        self.assertEqual(states, [(12, False), (12, True), (12, False)])

    def test_supplied_prompt_and_normalized_fallback(self):
        a = self.adapter
        supplied = '  Official format:\n(A) A compass.\n(B) A sundial.\n'
        options = ['A. A compass.', '(B) A sundial.', 'c) A coin.', 'None of these.']
        with patch.object(a, '_question_prompt', wraps=a._question_prompt) as formatter:
            a.answer({'prompt': supplied, 'question': 'Ignore this', 'options': options})
            self.assertEqual(formatter.call_args.args, (supplied,))
            a.answer({'prompt': supplied})
            self.assertEqual(formatter.call_args.args, (supplied,))
            a.answer('Which object?', options=options)
            self.assertEqual(formatter.call_args.args, (
                'Which object?\nA. A compass.\nB. A sundial.\nC. A coin.\nD. None of these.\n'
                'Return only the correct option letter.',))
            a.answer('Which objects?', options=['A compass.', 'A sundial.'], multiple=True)
            self.assertEqual(formatter.call_args.args, (
                'Which objects?\nA. A compass.\nB. A sundial.\nReturn all correct option letters, comma-separated.',))
            a.answer('What happened?')
            self.assertEqual(formatter.call_args.args, ('What happened?',))
        with self.assertRaisesRegex(ValueError, 'prompt must be nonempty'):
            a.answer({'prompt': '   ', 'question': 'Which object?'})

    def test_dialogue_future_guard_and_total_budget(self):
        a = self.adapter
        a.inject_dialogue(2., 'user', 'Remember the red object.')
        with self.assertRaises(ValueError):
            a.answer('Which object?', query_time=1.)
        a.answer('Which object?', query_time=2.)
        self.assertIsNone(a.temporary_state()['active_query_kv'])
        self.assertEqual(len(a.dialogue_events), 1)
        a.reset()
        self.assertEqual(len(a.dialogue_events), 0)
        self.assertIsNotNone(a.system_cache)
        a.answer('New stream state?', query_time=0.)
        a.config.total_budget_bytes = 1
        with self.assertRaises(MemoryError):
            a.push_frames([(3., Image.new('RGB', (112, 112)))])
        self.assertIsNotNone(a.report()['budget_violation'])

    def test_video_positions_follow_real_pts(self):
        a = self.adapter
        image = Image.new('RGB', (112, 112))
        features, positions, grid = a._prepare_pair([(4., image), (5., image)])
        self.assertEqual(features.shape, (1, 16, 56))
        self.assertTrue((positions[0] == a.video_origin + 8).all())
        self.assertEqual(int(positions[1].min()), a.video_origin)
        self.assertEqual(int(positions[1].max()), a.video_origin + 3)
        self.assertEqual(grid.tolist(), [[1, 8, 8]])

    def test_strict_parser_and_storage_aliases(self):
        self.assertTrue(parse_answer('A,C', ['a', 'b', 'c'], True)['valid'])
        self.assertFalse(parse_answer('A,C', ['a', 'b', 'c'])['valid'])
        self.assertFalse(parse_answer('A or B', ['a', 'b'])['valid'])
        x = torch.zeros(100)
        self.assertEqual(storage_report([x, x[:2]])['cpu'], 400)
        self.assertEqual(storage_report([x.clone(), x.clone()])['cpu'], 800)


if __name__ == '__main__':
    unittest.main()
