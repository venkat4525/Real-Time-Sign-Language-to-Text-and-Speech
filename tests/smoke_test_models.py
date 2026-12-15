"""Quick smoke test for all four architectures."""
import os, sys
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.config import load_config
from src.models.architectures import (
    LandmarkBiLSTM, FrameCNNLSTM,
    FeatureFusionModel, CrossAttentionFusionModel,
    build_model, compile_model
)

cfg = load_config()
nc = cfg.data.num_classes

# 1. Stream A
print("[1/4] LandmarkBiLSTM ...", end=" ")
m1 = LandmarkBiLSTM(cfg).build_model(nc)
print(f"OK  input={m1.input_shape}  output={m1.output_shape}  params={m1.count_params():,}")

# 2. Stream B
print("[2/4] FrameCNNLSTM ...", end=" ")
m2 = FrameCNNLSTM(cfg).build_model(nc)
print(f"OK  input={m2.input_shape}  output={m2.output_shape}  params={m2.count_params():,}")

# 3. Feature Fusion (concat)
print("[3/4] FeatureFusionModel ...", end=" ")
m3 = FeatureFusionModel(cfg).build_model(nc)
ins3 = [str(i.shape) for i in m3.inputs]
print(f"OK  inputs={ins3}  output={m3.output_shape}  params={m3.count_params():,}")

# 4. Cross-Attention Fusion
print("[4/4] CrossAttentionFusionModel ...", end=" ")
m4 = CrossAttentionFusionModel(cfg).build_model(nc)
ins4 = [str(i.shape) for i in m4.inputs]
print(f"OK  inputs={ins4}  output={m4.output_shape}  params={m4.count_params():,}")

# Factory test
print()
mf = build_model("stream_a", nc, cfg)
print(f"[factory] build_model('stream_a') -> name={mf.name}")

# Compile test
cm = compile_model(mf, cfg)
print(f"[compile] optimizer={cm.optimizer.__class__.__name__}  loss={cm.loss.__class__.__name__}")

print()
print("All 4 models built and verified successfully.")
