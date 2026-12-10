"""Development-only Kronos-mini smoke test; it never accesses final-test rows."""

from __future__ import annotations

import sys
from pathlib import Path

from data_pipeline import (DEVELOPMENT_LAST_INDEX, PREDICTION_LENGTH, create_history_window,
                           create_target_window, load_original_dataset, prepare_kronos_input,
                           validate_prediction_shape)

LOOKBACK = 646
TEMPERATURE = 1.0534985385235998
TOP_P = 0.9
TOP_K = 0
SAMPLE_COUNT = 1
SMOKE_TEST_TARGET_START_INDEX = 70_000
MODEL_ID = "NeoQuasar/Kronos-mini"
TOKENIZER_ID = "NeoQuasar/Kronos-Tokenizer-2k"


def run_smoke_test(csv_path: str | Path, kronos_source: str | Path) -> dict[str, object]:
    """Load the original API and forecast a development-only 120-row window."""
    kronos_source = str(Path(kronos_source).resolve())
    if kronos_source not in sys.path:
        sys.path.insert(0, kronos_source)
    import torch
    from model import Kronos, KronosPredictor, KronosTokenizer

    original_df = load_original_dataset(csv_path)
    # This approved smoke-test target is strictly inside development data.
    target_start_index = SMOKE_TEST_TARGET_START_INDEX
    history_df = create_history_window(original_df, target_start_index, LOOKBACK)
    target_df = create_target_window(original_df, target_start_index, PREDICTION_LENGTH)
    assert target_df.index.max() == SMOKE_TEST_TARGET_START_INDEX + PREDICTION_LENGTH - 1
    assert target_df.index.max() < DEVELOPMENT_LAST_INDEX + 1
    kronos_input, x_timestamp, y_timestamp = prepare_kronos_input(history_df, target_df)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tokenizer = KronosTokenizer.from_pretrained(TOKENIZER_ID).to(device).eval()
    model = Kronos.from_pretrained(MODEL_ID).to(device).eval()
    predictor = KronosPredictor(model=model, tokenizer=tokenizer, device=device, max_context=512)
    prediction = predictor.predict(kronos_input, x_timestamp, y_timestamp, PREDICTION_LENGTH,
                                   T=TEMPERATURE, top_k=TOP_K, top_p=TOP_P,
                                   sample_count=SAMPLE_COUNT, verbose=True)
    validate_prediction_shape(prediction)
    return {"prediction_shape": list(prediction.shape), "device": device,
            "development_target_start_index": target_start_index,
            "development_target_end_index": int(target_df.index.max()),
            "timestamps_are_series": True}
