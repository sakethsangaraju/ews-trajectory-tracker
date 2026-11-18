import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

from ews.data.loader import load_students
from ews.data.simulate import generate_dataset
from ews.features.engineering import build_feature_frame
from ews.model.train import train_model


@pytest.fixture(scope="session")
def sim_df(tmp_path_factory):
    p = tmp_path_factory.mktemp("d") / "sim.csv"
    generate_dataset().to_csv(p, index=False)
    return load_students(p)          # round-trips through CSV like real use


@pytest.fixture(scope="session")
def bundle(sim_df):
    return train_model(sim_df)


@pytest.fixture(scope="session")
def X8(sim_df):
    return build_feature_frame(sim_df, 8)
