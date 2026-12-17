import json
import os
from pathlib import Path
import runpy
import sys


def main():
    snapshot, module = Path(sys.argv[1]).resolve(), sys.argv[2]
    sys.path.insert(0, str(snapshot))
    from scripts import iterative_strong, simple_baseline

    iterative_strong.RESEARCH_ROOT = iterative_strong.RESEARCH_ROOT.resolve()
    if module == "scripts.iterative_strong":
        original = simple_baseline.Generator.__init__

        def observed_init(self, *args, **kwargs):
            original(self, *args, **kwargs)
            t = self.torch
            if self.dtype != "torch.bfloat16" or t.cuda.device_count() != 1:
                raise RuntimeError("Controlled experiments require one BF16 GPU")
            props = t.cuda.get_device_properties(self.device)
            from scripts.smoke_test_qwen3 import environment_info
            runtime = dict(environment=environment_info(), gpu_uuid=str(props.uuid),
                           gpu_name=props.name, dtype=self.dtype,
                           attention_backend=self.model.config._attn_implementation,
                           tf32_matmul=t.backends.cuda.matmul.allow_tf32,
                           tf32_cudnn=t.backends.cudnn.allow_tf32,
                           deterministic_algorithms=t.are_deterministic_algorithms_enabled(),
                           cudnn_deterministic=t.backends.cudnn.deterministic,
                           cudnn_benchmark=t.backends.cudnn.benchmark,
                           float32_matmul_precision=t.get_float32_matmul_precision(),
                           flash_sdp=t.backends.cuda.flash_sdp_enabled(),
                           mem_efficient_sdp=t.backends.cuda.mem_efficient_sdp_enabled(),
                           math_sdp=t.backends.cuda.math_sdp_enabled(),
                           cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
            with Path(os.environ["FOCUSADAPT_RUNTIME_PATH"]).open("x") as stream:
                json.dump(runtime, stream, indent=2)
                stream.write("\n")
        simple_baseline.Generator.__init__ = observed_init
    sys.argv = [module, *sys.argv[3:]]
    if module == "scripts.iterative_strong":
        iterative_strong.main()
    else:
        runpy.run_module(module, run_name="__main__")


if __name__ == "__main__":
    main()
