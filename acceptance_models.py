from __future__ import annotations

import polars as pl
from polars import selectors as cs
from sklearn.compose import ColumnTransformer
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import SplineTransformer
from sklearn.preprocessing import StandardScaler


CLASSIFIER = 'classifier'
MODEL = 'model'
PREPROCESSOR = 'preprocessor'
MODEL_GROUP_DEFAULT_COLUMN = '__sdkvjnekrvdf__slkjvnd'
MODEL_GROUP_DEFAULT_LEVEL = 'All Data'


def _get_numeric_columns(df: pl.DataFrame) -> list[str]:
    return list(
        df
        .clear()
        .select(cs.numeric())
        .schema
        .keys(),
    )


def _get_text_columns(df: pl.DataFrame) -> list[str]:
    return list(
        df
        .clear()
        .select(cs.string() | cs.enum() | cs.categorical())
        .schema
        .keys(),
    )


def _model_coefficients(
    model_group: str,
    pipeline: Pipeline,
) -> pl.DataFrame:
    feature_names = (
        pipeline[PREPROCESSOR].get_feature_names_out()
    )
    feature_values = (
        pipeline[MODEL][CLASSIFIER].coef_[0]
    )
    df = pl.DataFrame(
        data={
            'feature': feature_names,
            model_group: feature_values,
        },
        schema={
            'feature': pl.String,
            model_group: pl.Float64,
        },
    )
    return df


class AcceptanceModels:

    def __init__(
        self,
        df: pl.DataFrame,
        y_col: str,
        x_cols: tuple[str],
        model_group_column: str | None = None,
    ) -> None:

        self.model_group_column = (
            model_group_column
            if model_group_column is not None
            else MODEL_GROUP_DEFAULT_COLUMN
        )
        self.df = self._validate_df_for_grouping(df)
        self.y_col = y_col
        self.x_cols = x_cols
        self.pipelines = {
            model_group: self._create_pipeline(self.df)
            for (model_group,), _ in self.df.group_by(
                pl.col(self.model_group_column),
            )
        }

    def _validate_df_for_grouping(
        self,
        df: pl.DataFrame,
    ) -> pl.DataFrame:
        if self.model_group_column != MODEL_GROUP_DEFAULT_COLUMN:
            return df
        return df.with_columns(
            pl.lit(MODEL_GROUP_DEFAULT_LEVEL)
            .alias(MODEL_GROUP_DEFAULT_COLUMN),
        )

    def predict(self, df: pl.DataFrame) -> pl.DataFrame:

        df = self._validate_df_for_grouping(df)
        dfs: list[pl.DataFrame] = []

        for (model_group,), tdf in df.group_by(
            pl.col(self.model_group_column),
        ):
            pipeline = self.pipelines[model_group]
            classes = pipeline[MODEL][CLASSIFIER].classes_
            df_proba = pl.DataFrame(
                data=pipeline.predict_proba(self._create_X(tdf)),
                schema={
                    f'probability_{cls}': pl.Float64
                    for cls in classes
                },
            )
            dfs.append(pl.concat([tdf, df_proba], how='horizontal'))

        if len(dfs) == 0:
            key = list(self.pipelines.keys())[0]
            pipeline = self.pipelines[key]
            classes = pipeline[MODEL][CLASSIFIER].classes_
            df_proba = pl.DataFrame(
                schema={
                    f'probability_{cls}': pl.Float64
                    for cls in classes
                },
            )
            dfs.append(pl.concat([df, df_proba], how='horizontal'))

        df = pl.concat(dfs, how='vertical')

        if self.model_group_column == MODEL_GROUP_DEFAULT_COLUMN:
            df = df.drop(MODEL_GROUP_DEFAULT_COLUMN)

        return df

    def fit(self) -> None:
        for (model_group,), tdf in self.df.group_by(
            pl.col(self.model_group_column),
        ):
            self.pipelines[model_group].fit(
                self._create_X(tdf),
                self._create_y(tdf),
            )
        self._create_coefficients_dataframe()
        self._score_pipelines()

    def _score_pipelines(self) -> None:
        self.scores = {
            model_group: self.pipelines[model_group].score(
                self._create_X(tdf),
                self._create_y(tdf),
            )

            for (model_group,), tdf
            in self.df.group_by(
                pl.col(self.model_group_column),
            )
        }

    def _create_coefficients_dataframe(self) -> None:
        dfs: list[pl.DataFrame] = []
        for model_group, pipeline in self.pipelines.items():
            dfs.append(_model_coefficients(model_group, pipeline))

        self.coefficients = pl.concat(dfs, how='align')

    def _create_X(self, df: pl.DataFrame) -> pl.DataFrame:
        return df.select(pl.col(self.x_cols))

    def _create_y(self, df: pl.DataFrame) -> pl.Series:
        return df[self.y_col]

    def _create_model(self) -> Pipeline:
        clf = LogisticRegressionCV(
            alphas=[1000000, 100000, 1000, 10, 1.0],
            cv=StratifiedKFold(n_splits=5),
            l1_ratios=(1.0,),
            solver='saga',
            n_jobs=-1,
            max_iter=10000,
            scoring='roc_auc',
        )
        return Pipeline(
            steps=[
                (CLASSIFIER, clf),
            ],
        )

    def _create_preprocessor(self, df: pl.DataFrame) -> Pipeline:

        numeric_transformer = Pipeline(
            steps=[
                ('imputer', SimpleImputer(strategy='median')),
                ('splines', SplineTransformer()),
                ('scaler', StandardScaler()),
            ],
        )
        text_transformer = Pipeline(
            steps=[
                (
                    'encoder',
                    OneHotEncoder(
                        handle_unknown='ignore',
                        sparse_output=False,
                    ),
                ),
            ],
        )
        preprocessor = ColumnTransformer(
            transformers=[
                (
                    'numeric',
                    numeric_transformer,
                    _get_numeric_columns(self._create_X(df)),
                ),
                (
                    'text',
                    text_transformer,
                    _get_text_columns(self._create_X(df)),
                ),
            ],
            remainder='drop',
        ).set_output(transform='polars')
        preprocessor.fit(self._create_X(df))

        return FrozenEstimator(preprocessor)

    def _create_pipeline(self, df: pl.DataFrame) -> Pipeline:
        preprocessor = self._create_preprocessor(df)
        model = self._create_model()

        return Pipeline(
            steps=[
                (PREPROCESSOR, preprocessor),
                (MODEL, model),
            ],
        )
