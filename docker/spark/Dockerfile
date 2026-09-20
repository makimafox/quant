FROM apache/spark:4.0.1

# Keep the cluster image focused on the DE/Spark runtime. Modeling packages
# such as AutoGluon, PyTorch, CUDA and Ray belong in a separate image.
USER root

RUN python3 -m pip install --no-cache-dir --disable-pip-version-check \
	"pandas>=2.3.3" \
	"numpy>=1.25.0,<2.4.0" \
	"scipy>=1.15.3" \
	"pyarrow>=11.0.0"
