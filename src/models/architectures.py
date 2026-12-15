"""
src/models/architectures.py
============================
Dual-stream and fusion architectures for sign-language recognition.

Unified interface
-----------------
Every model class exposes:
    • build_model(num_classes) -> tf.keras.Model   (compiled, ready to train)
    • get_embedding_model()    -> tf.keras.Model   (output = penultimate embedding)

Four models
-----------
1. LandmarkBiLSTM           – Stream A (skeleton motion)
2. FrameCNNLSTM             – Stream B (spatial appearance)
3. FeatureFusionModel       – Concatenation of penultimate embeddings
4. CrossAttentionFusionModel – Multi-head cross-attention between streams
"""

from __future__ import annotations

import tensorflow as tf
from keras import layers, Model, Input
from keras.applications import MobileNetV2, EfficientNetB0
from typing import Optional, Tuple, List

from src.utils.config import load_config


# ================================================================== #
#  1.  STREAM A — Landmark BiLSTM / GRU                              #
# ================================================================== #

class LandmarkBiLSTM:
    """Two-layer Bidirectional LSTM (or GRU) over normalised landmark
    sequences with frame-to-frame velocity.

    Input shape : (batch, window_size, landmark_features)
                  e.g. (None, 30, 258)  — or 516 when velocity is appended.
    Output      : softmax over ``num_classes``.
    """

    def __init__(self, cfg=None):
        self.cfg = cfg or load_config()
        sa = self.cfg.stream_a

        # RNN cell type
        self.rnn_cls = (
            layers.Bidirectional
        )
        self.rnn_cell = (
            layers.LSTM if sa.rnn_type == "BiLSTM" else layers.GRU
        )

        self.hidden      = sa.hidden_units        # 256
        self.num_layers  = sa.num_layers           # 2
        self.dropout     = sa.dropout              # 0.4
        self.dense_units = sa.dense_units          # [256, 128]
        self.activation  = sa.activation           # "relu"

    # ----- feature dimension helper -------------------------------- #
    @property
    def input_features(self) -> int:
        """Number of features per frame (landmarks + optional velocity)."""
        lm = self.cfg.landmarks
        # (33 + 21 + 21) * 3 = 225  x,y,z coordinates
        base = (lm.num_pose + 2 * lm.num_hand) * 3     # 225
        if lm.use_velocity:
            base *= 2  # concat velocity of same dimensionality  → 450
        return base

    # ----- build full classification model ------------------------- #
    def build_model(self, num_classes: int) -> Model:
        """Return a compiled Keras model for training.

        Parameters
        ----------
        num_classes : int
            Number of sign-language gloss classes (including idle).

        Returns
        -------
        tf.keras.Model
        """
        window = self.cfg.data.window_size  # 30
        inp = Input(shape=(window, self.input_features), name="landmark_input")

        x = inp

        # Stack BiLSTM / BiGRU layers
        for i in range(self.num_layers):
            return_seq = (i < self.num_layers - 1)  # last layer returns final state
            x = layers.Bidirectional(
                self.rnn_cell(
                    self.hidden,
                    return_sequences=return_seq,
                    dropout=self.dropout,
                    recurrent_dropout=0.0,  # cuDNN compat
                    name=f"rnn_{i}",
                ),
                name=f"bi_rnn_{i}",
            )(x)
            x = layers.Dropout(self.dropout, name=f"rnn_drop_{i}")(x)

        # Dense head
        for j, units in enumerate(self.dense_units):
            x = layers.Dense(units, activation=self.activation,
                             name=f"dense_{j}")(x)
            x = layers.Dropout(self.dropout, name=f"dense_drop_{j}")(x)

        # Classification output
        out = layers.Dense(num_classes, activation="softmax",
                           name="landmark_output")(x)

        model = Model(inputs=inp, outputs=out, name="LandmarkBiLSTM")
        return model

    # ----- embedding extractor (for fusion) ------------------------ #
    def get_embedding_model(self, num_classes: int) -> Model:
        """Return a model whose output is the penultimate dense layer
        (before the final softmax).  Used by fusion models.
        """
        full = self.build_model(num_classes)
        # The layer just before the softmax is the last Dropout
        embed_layer = full.layers[-2]  # last dense_drop
        return Model(inputs=full.input,
                     outputs=embed_layer.output,
                     name="LandmarkBiLSTM_embed")

    # ----- temporal feature model (for cross-attention) ------------ #
    def get_temporal_feature_model(self, num_classes: int) -> Model:
        """Return a model that outputs the *sequence* from the first
        BiLSTM layer (before the second BiLSTM collapses time).
        Shape: (batch, window_size, 2*hidden).
        Used by CrossAttentionFusionModel.
        """
        window = self.cfg.data.window_size
        inp = Input(shape=(window, self.input_features),
                    name="landmark_input")

        x = inp
        # Only the first BiRNN layer, return_sequences=True
        x = layers.Bidirectional(
            self.rnn_cell(
                self.hidden,
                return_sequences=True,
                dropout=self.dropout,
                recurrent_dropout=0.0,
                name="rnn_0",
            ),
            name="bi_rnn_0",
        )(x)
        x = layers.Dropout(self.dropout, name="rnn_drop_0")(x)

        return Model(inputs=inp, outputs=x,
                     name="LandmarkBiLSTM_temporal")


# ================================================================== #
#  2.  STREAM B — Frame CNN + LSTM                                    #
# ================================================================== #

class FrameCNNLSTM:
    """TimeDistributed pretrained CNN backbone (MobileNetV2 or
    EfficientNet-B0) followed by an LSTM over frame embeddings.

    Input shape : (batch, window_size, H, W, 3)
                  e.g. (None, 30, 224, 224, 3)
    Output      : softmax over ``num_classes``.
    """

    def __init__(self, cfg=None):
        self.cfg = cfg or load_config()
        sb = self.cfg.stream_b

        self.backbone_name = sb.cnn_backbone       # "MobileNetV2"
        self.cnn_weights   = sb.cnn_weights         # "imagenet"
        self.freeze        = sb.freeze_backbone     # True
        self.fine_tune_at  = sb.fine_tune_at        # 100
        self.lstm_units    = sb.lstm_units           # 256
        self.dropout       = sb.dropout              # 0.3
        self.dense_units   = sb.dense_units          # [256]
        self.img_size      = self.cfg.data.img_size  # 224

    # ----- CNN backbone factory ------------------------------------ #
    def _build_backbone(self) -> Model:
        """Create and optionally freeze a pretrained CNN backbone.

        Returns
        -------
        tf.keras.Model
            Feature extractor outputting a 1-D embedding per frame.
        """
        input_shape = (self.img_size, self.img_size, 3)

        if self.backbone_name == "MobileNetV2":
            base = MobileNetV2(
                weights=self.cnn_weights,
                include_top=False,
                input_shape=input_shape,
                pooling="avg",           # GlobalAveragePooling → 1280-d
            )
        elif self.backbone_name == "EfficientNetB0":
            base = EfficientNetB0(
                weights=self.cnn_weights,
                include_top=False,
                input_shape=input_shape,
                pooling="avg",           # → 1280-d
            )
        else:
            raise ValueError(
                f"Unknown backbone: {self.backbone_name}. "
                "Choose 'MobileNetV2' or 'EfficientNetB0'."
            )

        # Freeze / partial-freeze
        if self.freeze:
            for layer in base.layers[:self.fine_tune_at]:
                layer.trainable = False
            # Layers from fine_tune_at onward remain trainable
            for layer in base.layers[self.fine_tune_at:]:
                layer.trainable = True
        else:
            base.trainable = True

        return base

    # ----- build full classification model ------------------------- #
    def build_model(self, num_classes: int) -> Model:
        """Return a compiled Keras model for training.

        Parameters
        ----------
        num_classes : int
            Number of sign-language gloss classes (including idle).

        Returns
        -------
        tf.keras.Model
        """
        window = self.cfg.data.window_size  # 30
        inp = Input(
            shape=(window, self.img_size, self.img_size, 3),
            name="frame_input",
        )

        # --- Spatial feature extraction per frame ---
        backbone = self._build_backbone()
        x = layers.TimeDistributed(backbone, name="td_cnn")(inp)
        # x shape: (batch, 30, cnn_embed_dim)  e.g. 1280 for MobileNetV2

        # --- Temporal modelling over frame embeddings ---
        x = layers.LSTM(
            self.lstm_units,
            return_sequences=False,
            dropout=self.dropout,
            name="frame_lstm",
        )(x)
        x = layers.Dropout(self.dropout, name="frame_lstm_drop")(x)

        # Dense head
        for j, units in enumerate(self.dense_units):
            x = layers.Dense(units, activation="relu",
                             name=f"frame_dense_{j}")(x)
            x = layers.Dropout(self.dropout, name=f"frame_dense_drop_{j}")(x)

        # Classification output
        out = layers.Dense(num_classes, activation="softmax",
                           name="frame_output")(x)

        model = Model(inputs=inp, outputs=out, name="FrameCNNLSTM")
        return model

    # ----- embedding extractor (for fusion) ------------------------ #
    def get_embedding_model(self, num_classes: int) -> Model:
        """Return a model whose output is the penultimate dense layer."""
        full = self.build_model(num_classes)
        embed_layer = full.layers[-2]  # last dense_drop
        return Model(inputs=full.input,
                     outputs=embed_layer.output,
                     name="FrameCNNLSTM_embed")

    # ----- spatial feature sequence (for cross-attention) ---------- #
    def get_spatial_feature_model(self) -> Model:
        """Return a model that outputs per-frame CNN embeddings
        *before* the LSTM collapses time.
        Shape: (batch, window_size, cnn_embed_dim).
        Used by CrossAttentionFusionModel.
        """
        window = self.cfg.data.window_size
        inp = Input(
            shape=(window, self.img_size, self.img_size, 3),
            name="frame_input",
        )

        backbone = self._build_backbone()
        x = layers.TimeDistributed(backbone, name="td_cnn")(inp)
        # x: (batch, 30, 1280)

        return Model(inputs=inp, outputs=x,
                     name="FrameCNNLSTM_spatial")


# ================================================================== #
#  3.  FEATURE-LEVEL CONCATENATION FUSION                             #
# ================================================================== #

class FeatureFusionModel:
    """Concatenates the penultimate dense embeddings of Stream A
    and Stream B, then passes through a shared classification head.

    Inputs : landmark tensor  +  frame tensor  (two-input model)
    Output : softmax over ``num_classes``
    """

    def __init__(self, cfg=None):
        self.cfg = cfg or load_config()
        self.stream_a = LandmarkBiLSTM(self.cfg)
        self.stream_b = FrameCNNLSTM(self.cfg)

    def build_model(self, num_classes: int) -> Model:
        """Build the concatenation-fusion model.

        Parameters
        ----------
        num_classes : int

        Returns
        -------
        tf.keras.Model
            Two-input model (landmark_input, frame_input).
        """
        # --- Stream A embedding ---
        embed_a = self.stream_a.get_embedding_model(num_classes)
        # --- Stream B embedding ---
        embed_b = self.stream_b.get_embedding_model(num_classes)

        # --- Concatenate penultimate features ---
        concat = layers.Concatenate(name="fusion_concat")(
            [embed_a.output, embed_b.output]
        )

        # --- Shared fusion head ---
        x = layers.Dense(256, activation="relu", name="fusion_dense_0")(concat)
        x = layers.Dropout(0.4, name="fusion_drop_0")(x)
        x = layers.Dense(128, activation="relu", name="fusion_dense_1")(x)
        x = layers.Dropout(0.3, name="fusion_drop_1")(x)

        out = layers.Dense(num_classes, activation="softmax",
                           name="fusion_output")(x)

        model = Model(
            inputs=[embed_a.input, embed_b.input],
            outputs=out,
            name="FeatureFusionModel",
        )
        return model


# ================================================================== #
#  4.  CROSS-ATTENTION FUSION                                         #
# ================================================================== #

class CrossAttentionFusionModel:
    """Multi-head cross-attention between Stream A's temporal landmark
    features and Stream B's per-frame CNN spatial embeddings.

    Stream A query attends to Stream B keys/values and vice-versa.
    The attended representations are concatenated and classified.

    Inputs : landmark tensor  +  frame tensor  (two-input model)
    Output : softmax over ``num_classes``
    """

    def __init__(self, cfg=None):
        self.cfg = cfg or load_config()
        fus = self.cfg.fusion

        self.num_heads = fus.cross_attention_heads   # 4
        self.key_dim   = fus.cross_attention_dim     # 128

        self.stream_a = LandmarkBiLSTM(self.cfg)
        self.stream_b = FrameCNNLSTM(self.cfg)

    def build_model(self, num_classes: int) -> Model:
        """Build the cross-attention fusion model.

        Architecture
        ------------
        1. Extract temporal sequence from Stream A  (batch, T, D_a)
        2. Extract spatial sequence from Stream B   (batch, T, D_b)
        3. Project both to a common dimension ``key_dim``
        4. Cross-attend A→B and B→A with MultiHeadAttention
        5. Concatenate attended outputs, pool, and classify

        Parameters
        ----------
        num_classes : int

        Returns
        -------
        tf.keras.Model
            Two-input model (landmark_input, frame_input).
        """
        # --- Stream A: temporal features (batch, T, 2*hidden) ------
        temporal_model = self.stream_a.get_temporal_feature_model(num_classes)
        seq_a = temporal_model.output  # (batch, 30, 512)

        # --- Stream B: spatial features (batch, T, cnn_embed) ------
        spatial_model = self.stream_b.get_spatial_feature_model()
        seq_b = spatial_model.output  # (batch, 30, 1280)

        # --- Project to common dimension ---------------------------
        proj_a = layers.Dense(
            self.key_dim, activation="relu", name="proj_a"
        )(seq_a)  # (batch, T, key_dim)

        proj_b = layers.Dense(
            self.key_dim, activation="relu", name="proj_b"
        )(seq_b)  # (batch, T, key_dim)

        # --- Cross-Attention: A queries B --------------------------
        # query=A, key/value=B  → "what spatial info is relevant to
        #                          this skeletal motion?"
        attn_a2b = layers.MultiHeadAttention(
            num_heads=self.num_heads,
            key_dim=self.key_dim // self.num_heads,
            dropout=0.1,
            name="cross_attn_a2b",
        )(query=proj_a, key=proj_b, value=proj_b)
        # (batch, T, key_dim)

        # --- Cross-Attention: B queries A --------------------------
        # query=B, key/value=A  → "what motion context matches this
        #                          spatial frame?"
        attn_b2a = layers.MultiHeadAttention(
            num_heads=self.num_heads,
            key_dim=self.key_dim // self.num_heads,
            dropout=0.1,
            name="cross_attn_b2a",
        )(query=proj_b, key=proj_a, value=proj_a)
        # (batch, T, key_dim)

        # --- Residual + LayerNorm ----------------------------------
        attn_a = layers.Add(name="res_a")([proj_a, attn_a2b])
        attn_a = layers.LayerNormalization(name="ln_a")(attn_a)

        attn_b = layers.Add(name="res_b")([proj_b, attn_b2a])
        attn_b = layers.LayerNormalization(name="ln_b")(attn_b)

        # --- Concatenate along feature axis ------------------------
        fused = layers.Concatenate(axis=-1, name="xattn_concat")(
            [attn_a, attn_b]
        )  # (batch, T, 2*key_dim)

        # --- Temporal pooling: GlobalAveragePooling over time ------
        pooled = layers.GlobalAveragePooling1D(name="xattn_pool")(fused)
        # (batch, 2*key_dim)

        # --- Classification head -----------------------------------
        x = layers.Dense(256, activation="relu", name="xattn_dense_0")(pooled)
        x = layers.Dropout(0.4, name="xattn_drop_0")(x)
        x = layers.Dense(128, activation="relu", name="xattn_dense_1")(x)
        x = layers.Dropout(0.3, name="xattn_drop_1")(x)

        out = layers.Dense(num_classes, activation="softmax",
                           name="xattn_output")(x)

        model = Model(
            inputs=[temporal_model.input, spatial_model.input],
            outputs=out,
            name="CrossAttentionFusionModel",
        )
        return model


# ================================================================== #
#  5.  LATE FUSION (WEIGHTED SOFTMAX PROBABILITIES)                   #
# ================================================================== #

class LateFusionModel:
    """Late fusion: weighted softmax combination of Stream A and Stream B.

    Inputs : landmark tensor + frame tensor (two-input model)
    Output : weighted softmax probability distribution over num_classes
    """

    def __init__(self, cfg=None):
        self.cfg = cfg or load_config()
        self.stream_a = LandmarkBiLSTM(self.cfg)
        self.stream_b = FrameCNNLSTM(self.cfg)
        fus = getattr(self.cfg, "fusion", None)
        self.weights = getattr(fus, "late_fusion_weights", [0.5, 0.5]) if fus else [0.5, 0.5]

    def build_model(self, num_classes: int) -> Model:
        model_a = self.stream_a.build_model(num_classes)
        model_b = self.stream_b.build_model(num_classes)

        w_a = float(self.weights[0])
        w_b = float(self.weights[1])
        # Normalize weights
        total = w_a + w_b
        w_a /= total
        w_b /= total

        # Weight each stream output
        scaled_a = layers.Lambda(lambda x: x * w_a, name="weighted_stream_a")(model_a.output)
        scaled_b = layers.Lambda(lambda x: x * w_b, name="weighted_stream_b")(model_b.output)

        fused_out = layers.Add(name="late_fusion_output")([scaled_a, scaled_b])

        model = Model(
            inputs=[model_a.input, model_b.input],
            outputs=fused_out,
            name="LateFusionModel",
        )
        return model


# ================================================================== #
#  FACTORY — build any model from a string key                        #
# ================================================================== #

MODEL_REGISTRY = {
    "stream_a":        LandmarkBiLSTM,
    "stream_b":        FrameCNNLSTM,
    "late_fusion":     LateFusionModel,
    "concat":          FeatureFusionModel,
    "cross_attention": CrossAttentionFusionModel,
}


def build_model(
    mode: str,
    num_classes: int,
    cfg=None,
) -> Model:
    """Factory function: instantiate and build any architecture by name.

    Parameters
    ----------
    mode : str
        One of ``"stream_a"``, ``"stream_b"``, ``"concat"``,
        ``"cross_attention"``.
    num_classes : int
        Number of output classes.
    cfg : SimpleNamespace, optional
        Loaded config; defaults to ``load_config()``.

    Returns
    -------
    tf.keras.Model
        Un-compiled Keras model ready for ``model.compile(...)``.

    Raises
    ------
    ValueError
        If ``mode`` is not in the registry.
    """
    if mode not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown mode '{mode}'. Choose from {list(MODEL_REGISTRY)}"
        )

    arch_cls = MODEL_REGISTRY[mode]
    arch = arch_cls(cfg=cfg)
    return arch.build_model(num_classes)


# ================================================================== #
#  Convenience: compile helper                                        #
# ================================================================== #

def compile_model(model: Model, cfg=None) -> Model:
    """Compile a model with optimizer, loss, and metrics from config.

    Parameters
    ----------
    model : tf.keras.Model
    cfg : SimpleNamespace, optional

    Returns
    -------
    tf.keras.Model
        The same model, now compiled.
    """
    cfg = cfg or load_config()
    tr = cfg.training

    import keras

    # Optimizer
    if tr.optimizer == "adam":
        opt = keras.optimizers.Adam(
            learning_rate=tr.learning_rate,
            weight_decay=tr.weight_decay if hasattr(tr, 'weight_decay') else 0,
        )
    elif tr.optimizer == "sgd":
        opt = keras.optimizers.SGD(
            learning_rate=tr.learning_rate,
            momentum=0.9,
        )
    else:
        opt = keras.optimizers.get(tr.optimizer)

    model.compile(
        optimizer=opt,
        loss=keras.losses.CategoricalCrossentropy(
            label_smoothing=tr.label_smoothing,
        ),
        metrics=[
            "accuracy",
            keras.metrics.TopKCategoricalAccuracy(k=5, name="top5_acc"),
        ],
    )
    return model


# ================================================================== #
#  Quick self-test (run this file directly)                           #
# ================================================================== #

if __name__ == "__main__":
    import os, sys

    # Add project root to path so imports work when running standalone
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)
    )))
    sys.path.insert(0, project_root)

    cfg = load_config()
    num_classes = cfg.data.num_classes  # 100

    print("=" * 60)
    print("Building all four architectures …")
    print("=" * 60)

    # 1. Stream A
    print("\n[1/4] LandmarkBiLSTM")
    m1 = LandmarkBiLSTM(cfg).build_model(num_classes)
    m1.summary(line_length=90, print_fn=lambda s: print("  " + s))

    # 2. Stream B
    print("\n[2/4] FrameCNNLSTM")
    m2 = FrameCNNLSTM(cfg).build_model(num_classes)
    m2.summary(line_length=90, print_fn=lambda s: print("  " + s))

    # 3. Feature Fusion (concat)
    print("\n[3/4] FeatureFusionModel")
    m3 = FeatureFusionModel(cfg).build_model(num_classes)
    m3.summary(line_length=90, print_fn=lambda s: print("  " + s))

    # 4. Cross-Attention Fusion
    print("\n[4/4] CrossAttentionFusionModel")
    m4 = CrossAttentionFusionModel(cfg).build_model(num_classes)
    m4.summary(line_length=90, print_fn=lambda s: print("  " + s))

    print("\n✅ All models built successfully.")
