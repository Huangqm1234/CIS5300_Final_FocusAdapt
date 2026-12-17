import ast
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml
from scripts import simple_baseline as simple, strong_baseline as direct, score
from scripts import constrained_decoding_exp022 as decoder
from tests.test_scoring import WordTokenizer, FakeNLI, prediction, fact

ROOT = simple.PROJECT_ROOT


class ModelConfigTests(unittest.TestCase):
    def config(self, model='Qwen/Qwen3-4B'):
        return dict(model_id=model, revision=simple.MODEL_REGISTRY[model], local_dir='fixture',
                    enable_thinking=False, generation=dict(do_sample=False,num_beams=1,repetition_penalty=1.0))

    def validate(self, config, metadata=None, token_bytes=b'fixture'):
        metadata = metadata or dict(repo_id=config['model_id'],revision=config['revision'],download_status='complete')
        with patch.object(Path,'read_text',return_value=json.dumps(metadata)), \
             patch.object(Path,'read_bytes',return_value=token_bytes), \
             patch.object(simple,'TOKENIZER_SHA256',{'tokenizer.json':simple.digest(b'fixture')}):
            return simple.check_model_config(config)

    def test_registered_models_and_historical_default(self):
        historical=yaml.safe_load((ROOT/'configs/model.yaml').read_text())
        self.assertEqual(historical['model_id'],simple.MODEL_ID)
        for model in simple.MODEL_REGISTRY:
            self.validate(self.config(model))

    def test_unknown_floating_or_wrong_pinned_revision_rejected(self):
        for updates in ({'model_id':'Qwen/Qwen3-8B'}, {'revision':'main'}, {'revision':'a'*40}):
            config=self.config(); config.update(updates)
            with self.assertRaisesRegex(ValueError,'registered'):
                self.validate(config)

    def test_wrong_directory_metadata_incomplete_and_tokenizer_rejected(self):
        for updates in ({'repo_id':simple.MODEL_ID}, {'revision':simple.MODEL_REVISION}, {'download_status':'pending'}):
            c=self.config(); m=dict(repo_id=c['model_id'],revision=c['revision'],download_status='complete'); m.update(updates)
            with self.assertRaisesRegex(ValueError,'provenance'):
                self.validate(c,m)
        with self.assertRaisesRegex(ValueError,'tokenizer asset'):
            self.validate(self.config(),token_bytes=b'wrong')

    def test_decoding_policy_rejected(self):
        for key,value in [('do_sample',True),('num_beams',2),('repetition_penalty',1.1)]:
            c=self.config(); c['generation'][key]=value
            with self.assertRaisesRegex(ValueError,'greedy'):
                self.validate(c)

    def test_cross_model_resume_rejected_before_output_write(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'predictions.jsonl'
            identities=[]
            with patch.object(Path,'read_bytes',return_value=b'fixture'):
                for model in simple.MODEL_REGISTRY:
                    identities.append(simple.run_identity(self.config(model),'dev',Path('data'),[],output,'strict'))
            self.assertNotEqual(identities[0][1],identities[1][1])
            identity,fingerprint=identities[0]
            _,meta,path=simple.prepare_output(output,identity,fingerprint,[],{},None,False)
            simple.write_metadata(path,meta)
            with self.assertRaisesRegex(ValueError,'provenance mismatch'):
                simple.prepare_output(output,*identities[1],[],{},None,True)
            self.assertFalse(output.exists())


class FrozenMethodTests(unittest.TestCase):
    def test_frozen_decoder_is_exact_exp022_snapshot(self):
        old=ROOT/'outputs/strong_baseline/iterative_research/hardware_controlled_20261117/v6/scripts/constrained_decoding.py'
        self.assertEqual(Path(decoder.__file__).read_bytes(),old.read_bytes())

    def test_prompts_parsers_budget_algorithms_unchanged(self):
        original=ROOT/'outputs/model_scale/qwen3_4b/setup/original_source/scripts'
        for name,functions in {'simple_baseline.py':['prompt_template','build_messages','generate_request','section_plan'],
                               'strong_baseline.py':['build_messages','parse_sections','generate_request'],
                               'score.py':['evaluate','compute_focus_swap_metrics','fact_status']}.items():
            before=ast.parse((original/name).read_text()); after=ast.parse((ROOT/'scripts'/name).read_text())
            if name == 'score.py':

                evaluate = next(x for x in after.body if isinstance(x, ast.FunctionDef) and x.name == 'evaluate')
                wrapper = evaluate.body[-1].value
                self.assertIsInstance(wrapper, ast.Call)
                self.assertEqual(wrapper.func.id, 'add_essential_metrics')
                self.assertEqual(len(wrapper.args), 1)
                self.assertEqual(wrapper.keywords, [])
                evaluate.body[-1].value = wrapper.args[0]
            for function in functions:
                a=[ast.dump(x) for x in before.body if isinstance(x,ast.FunctionDef) and x.name==function]
                b=[ast.dump(x) for x in after.body if isinstance(x,ast.FunctionDef) and x.name==function]
                self.assertTrue(a,function)
                self.assertEqual(a,b,function)
        self.assertEqual((original/'token_budget.py').read_bytes(),(ROOT/'scripts/token_budget.py').read_bytes())

    def test_eight_metrics_equal_original_evaluator(self):
        path=ROOT/'outputs/model_scale/qwen3_4b/setup/original_source/scripts/score.py'
        spec=importlib.util.spec_from_file_location('original_score',path)
        original=importlib.util.module_from_spec(spec); spec.loader.exec_module(original)
        a=prediction('a'); b=prediction('b',focus='b'); a['pair_id']=b['pair_id']='pair'
        facts=[fact('f',claim='The rotor moves.'),fact('g',topic='b',claim='The stator is stationary.')]
        probs={('The rotor spins.','The rotor moves.'):(.9,.01)}

        with patch.object(score, 'add_essential_metrics', side_effect=lambda result: result):
            self.assertEqual(original.evaluate([a,b],facts,WordTokenizer(),FakeNLI(probs)),
                             score.evaluate([a,b],facts,WordTokenizer(),FakeNLI(probs)))

    def test_historical_artifacts_preserved(self):
        manifest=json.loads((ROOT/'outputs/model_scale/qwen3_4b/setup/historical_manifest.json').read_text())
        for name,entry in manifest.items():
            data=(ROOT/name).read_bytes()
            if name in ('report.md','simple-baseline.md','strong-baseline.md','scoring.md'):
                data=data[:entry['size']]
            self.assertEqual(simple.digest(data),entry['sha256'],name)

    def test_no_gold_access_in_generators(self):
        for module in (simple,direct,decoder):
            tree=ast.parse(Path(module.__file__).read_text())
            strings=[x.value for x in ast.walk(tree) if isinstance(x,ast.Constant) and isinstance(x.value,str)]
            self.assertFalse(any('facts.jsonl' in value for value in strings))


if __name__=='__main__': unittest.main()
