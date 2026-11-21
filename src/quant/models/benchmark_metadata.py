"""Explicit labels for exploratory model-native research outputs."""


def native_benchmark_metadata() -> dict[str, str]:
    """Refer to the controlled contract without claiming native-run compliance."""
    return {
        'benchmark_mode': 'NATIVE_MODEL',
        'controlled_benchmark_reference': 'research/quant/benchmarks/gold_117_feature_contract.json',
        'controlled_benchmark_version': 'gold-117-controlled-v1',
        'controlled_benchmark_compliance': 'NOT_ASSERTED',
    }
