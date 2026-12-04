from decimal import Decimal
from data5580_hw.models.prediction import Prediction
from data5580_hw.services.prediction_service import PredictionService, _expected_feature_count

def test_create_prediction(app):
    with app.app_context():
        prediction = Prediction(
            features=[8.3252, 41.0, 6.984127, 1.02381, 322.0, 2.555556, 37.88, -122.23]
        )
        prediction_service = PredictionService()

        prediction = prediction_service.create_prediction(
            model_name="california-housing",
            model_version="1",
            prediction=prediction
        )
        
        assert prediction.label_numeric is not None
        # Accept either float or Decimal.
        assert isinstance(prediction.label_numeric, (float, Decimal))


class _ColumnSchema:
    def __init__(self, count):
        self.inputs = [object()] * count

    def is_tensor_spec(self):
        return False


class _PyfuncModel:
    class _Metadata:
        def get_input_schema(self):
            return _ColumnSchema(8)

    metadata = _Metadata()


def test_pyfunc_feature_count_comes_from_input_schema():
    assert _expected_feature_count(_PyfuncModel()) == 8