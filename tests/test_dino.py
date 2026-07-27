import pytest


@pytest.mark.integration
def test_dino_feature_shape_requires_local_model():
    pytest.skip("DINO inference is an explicit integration test")
