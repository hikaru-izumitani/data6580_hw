import uuid
from dataclasses import asdict

from flask import jsonify, request

from data5580_hw.models.prediction import Prediction
from data5580_hw.services.database.database_client import db
from data5580_hw.services.prediction_service import prediction_service
from data5580_hw.services.database.prediction_sql import PredictionSQL
import json

from data5580_hw.gateways import mlflow_gateway

#gateway




class PredictionController(object):
    @staticmethod
    def create_prediction(model_name, model_version) -> tuple[dict, int]:
        try:
            # 1. Validation
            request_data = request.get_json(silent=True)
            if not isinstance(request_data, dict) or "features" not in request_data:
                raise ValueError("Invalid input data: features are required.")
            features = request_data["features"]
            prediction = Prediction(
                features=features,
            )

            # 2. Connect to the service layer
            prediction = prediction_service.create_prediction(
                model_name=model_name,
                model_version=model_version,
                prediction=prediction)
            body = prediction.to_dict()
            body["label"] = prediction.label_numeric
            return jsonify(body), 200
        # 3. Error handling
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        except (KeyError, FileNotFoundError, LookupError) as e:
            error_msg = f"Model '{model_name}' (version '{model_version}') was not found"
            return jsonify({"error": error_msg}), 404
        except Exception as e:
            return jsonify({"error": "An internal error occurred."}), 500
    # def get_prediction(prediction_id: str) -> tuple[dict, int]:
    @staticmethod
    def get_prediction(prediction_id: str) -> tuple[dict, int]:
        # 1 import from PredictionSQL
        prediction = Prediction.from_prediction_sql(prediction_id)
        # 2. error handling
        if not prediction:
            return jsonify({"error": "Prediction not found"}), 404
        return jsonify(prediction.to_dict()), 200
    
    @classmethod
    def get_prediction_sql(cls, id_: str) -> 'PredictionSQL':
    # connect query, but depending on the database, it is not hexagonal.
        return db.session.query(PredictionSQL).filter_by(id=id_).first()

prediction_controller = PredictionController()