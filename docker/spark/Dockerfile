FROM apache/spark:4.0.1

COPY --from=ghcr.io/astral-sh/uv:0.11.17 /uv /uvx /bin/

USER root

RUN uv pip install --system --no-cache \
	"autogluon>=1.6.1" \
	"pandas>=2.3.3" \
	"numpy>=1.25.0,<2.4.0" \
	"scipy>=1.15.3" \
	"torch>=2.10.0,<2.14.0" \
	"joblib>=1.6.0" \
	"matplotlib>=3.7.0,<3.11.2" \
	"optuna>=5.0.0" \
	"seaborn>=0.13.2" \
	"tqdm>=4.70.1" \
	pyarrow