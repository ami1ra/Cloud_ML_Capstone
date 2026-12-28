import unittest

from src.inference import predict_machine_failure


class TestMachineFailureInference(unittest.TestCase):

    def setUp(self):
        self.valid_readings = {
            "Type": "L",
            "Air temperature [K]": 298.1,
            "Process temperature [K]": 308.6,
            "Rotational speed [rpm]": 1500,
            "Torque [Nm]": 40.0,
            "Tool wear [min]": 100
        }

    def test_valid_input(self):
        result = predict_machine_failure(self.valid_readings)

        self.assertIn(result["predicted_class"], [0, 1])
        self.assertIn(
            result["prediction_label"],
            ["Failure", "No Failure"]
        )
        self.assertIn("model_version", result)
        self.assertIn("model_score", result)
        self.assertIn("threshold", result)

    def test_missing_field(self):
        readings = self.valid_readings.copy()
        del readings["Torque [Nm]"]

        with self.assertRaises(ValueError):
            predict_machine_failure(readings)

    def test_unsupported_machine_type(self):
        readings = self.valid_readings.copy()
        readings["Type"] = "X"

        with self.assertRaises(ValueError):
            predict_machine_failure(readings)

    def test_non_numeric_value(self):
        readings = self.valid_readings.copy()
        readings["Torque [Nm]"] = "invalid"

        with self.assertRaises(ValueError):
            predict_machine_failure(readings)

    def test_non_finite_value(self):
        readings = self.valid_readings.copy()
        readings["Torque [Nm]"] = float("inf")

        with self.assertRaises(ValueError):
            predict_machine_failure(readings)

    def test_input_must_be_dictionary(self):
        with self.assertRaises(ValueError):
            predict_machine_failure("invalid input")


if __name__ == "__main__":
    unittest.main()