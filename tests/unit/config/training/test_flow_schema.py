from spectramr.config.schemas.training.flow import FlowConfig


class TestFlowConfig:
    def test_defaults(self):
        assert FlowConfig().num_inference_steps == 50

    def test_custom_values(self):
        assert FlowConfig(num_inference_steps=10).num_inference_steps == 10
