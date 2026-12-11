from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from sklearn.datasets import make_classification

from acceptance_models import _get_numeric_columns
from acceptance_models import _get_text_columns
from acceptance_models import AcceptanceModels
from acceptance_models import MODEL_GROUP_DEFAULT_COLUMN
from acceptance_models import MODEL_GROUP_DEFAULT_LEVEL


@pytest.fixture
def training_data():

    rng = np.random.default_rng(42)
    n_samples = 500
    X_num, y = make_classification(
        n_samples=n_samples,
        n_features=4,
        random_state=42,
    )
    df = pl.DataFrame(
        X_num,
        schema=['num_1', 'num_2', 'num_3', 'num_4'],
    ).with_columns(
        pl.lit(y)
        .alias('y_col'),

        pl.lit(rng.choice(['red', 'blue', 'green'], size=n_samples))
        .alias('string_col'),

        pl.lit(rng.choice(['low', 'medium', 'high'], size=n_samples))
        .cast(pl.Enum(('low', 'medium', 'high')))
        .alias('enum_col'),

    )
    return df


@pytest.fixture
def polars_dtypes_frame():

    schema = {
        # Signed integers
        'int8': pl.Int8,
        'int16': pl.Int16,
        'int32': pl.Int32,
        'int64': pl.Int64,
        'int128': pl.Int128,

        # Unsigned integers
        'uint8': pl.UInt8,
        'uint16': pl.UInt16,
        'uint32': pl.UInt32,
        'uint64': pl.UInt64,
        'uint128': pl.UInt128,

        # Floating point & exact decimal
        'float16': pl.Float16,
        'float32': pl.Float32,
        'float64': pl.Float64,
        'decimal': pl.Decimal(precision=18, scale=4),

        # Temporal
        'date': pl.Date,
        'datetime': pl.Datetime,
        'duration': pl.Duration,
        'time': pl.Time,

        # String & categoricals
        'string': pl.String,  # pl.Utf8 is an alias for pl.String
        'categorical': pl.Categorical,
        'enum': pl.Enum(['low', 'medium', 'high']),

        # Nested
        'array': pl.Array(pl.Int64, 2),
        'list': pl.List(pl.Int64),
        'struct': pl.Struct({'x': pl.Int64, 'y': pl.String}),
        'map': pl.Map(pl.String, pl.Int64),

        # Other
        'binary': pl.Binary,
        'boolean': pl.Boolean,
        'null': pl.Null,
        'object': pl.Object,
    }

    return pl.DataFrame(schema=schema)


def test_get_numeric_columns(polars_dtypes_frame):

    numeric_columns = set(
        _get_numeric_columns(polars_dtypes_frame),
    )
    expected = {
        'int8',
        'int16',
        'int32',
        'int64',
        'int128',
        'uint8',
        'uint16',
        'uint32',
        'uint64',
        'uint128',
        'float16',
        'float32',
        'float64',
        'decimal',
    }
    assert numeric_columns == expected


def test_get_text_columns(polars_dtypes_frame):

    text_columns = set(
        _get_text_columns(polars_dtypes_frame),
    )
    expected = {
        'string',
        'categorical',
        'enum',
    }
    assert text_columns == expected


def test_acceptance_model_with_model_group_column(training_data):

    y_col = 'y_col'
    x_cols = (
        'num_1',
        'num_2',
        'num_3',
        'num_4',
        'string_col',
    )
    model_group_column = 'enum_col'
    acpt_models = AcceptanceModels(
        training_data,
        y_col,
        x_cols,
        model_group_column,
    )
    acpt_models.fit()
    coef = acpt_models.coefficients
    assert set(coef.columns) == {'feature', 'low', 'medium', 'high'}
    scores = acpt_models.scores
    assert set(scores.keys()) == {'low', 'medium', 'high'}

    training_data = acpt_models.predict(training_data)
    assert {'probability_0', 'probability_1'} < set(training_data.columns)


def test_predict_on_empty_dataframe(training_data):

    y_col = 'y_col'
    x_cols = (
        'num_1',
        'num_2',
        'num_3',
        'num_4',
        'string_col',
    )
    model_group_column = 'enum_col'
    acpt_models = AcceptanceModels(
        training_data,
        y_col,
        x_cols,
        model_group_column,
    )
    acpt_models.fit()
    df = acpt_models.predict(training_data.clear())
    assert {'probability_0', 'probability_1'} < set(df.columns)


def test_acceptance_model_no_model_group_column(training_data):

    y_col = 'y_col'
    x_cols = (
        'num_1',
        'num_2',
        'num_3',
        'num_4',
        'string_col',
        'enum_col',
    )
    acpt_models = AcceptanceModels(
        training_data,
        y_col,
        x_cols,
    )
    acpt_models.fit()
    coef = acpt_models.coefficients
    assert set(coef.columns) == {'feature', MODEL_GROUP_DEFAULT_LEVEL}
    scores = acpt_models.scores
    assert set(scores.keys()) == {MODEL_GROUP_DEFAULT_LEVEL}

    training_data = acpt_models.predict(training_data)
    assert {'probability_0', 'probability_1'} < set(training_data.columns)

    assert MODEL_GROUP_DEFAULT_COLUMN not in training_data.columns
