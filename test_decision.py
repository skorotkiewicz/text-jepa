import unittest

from pydantic import ValidationError

from decision import Choice, DecisionModel, DecisionRequest, Encoder


class DecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = DecisionModel(Encoder())

    def decide(self, state, questions):
        payload = DecisionRequest.model_validate({"model": "jepa", "state": state, "questions": questions})
        result = self.model.decide(payload)
        self.assertEqual(result["model"], "jepa")
        self.assertGreater(result["usage"]["input_tokens"], 0)
        self.assertEqual(result["usage"]["output_tokens"], 0)
        return result["answers"]

    def test_choice_binds_answer_to_question_subject(self):
        criteria = {"r": "Red", "b": "Blue", "g": "Green"}
        answers = self.decide("The red ball is inside the blue box.", {
            "ball": {"type": "choice", "instructions": "What color is the ball?", "criteria": criteria},
            "box": {"type": "choice", "instructions": "What color is the box?", "criteria": criteria},
        })
        self.assertEqual(answers["ball"]["choice"], "r")
        self.assertEqual(answers["box"]["choice"], "b")
        self.assertAlmostEqual(sum(answers["ball"]["probabilities"].values()), 1, places=3)

    def test_choice_accepts_array_and_returns_label(self):
        criteria = ["blue", "red", "green"]
        answer = self.decide("The ball is red.", {
            "ball": {"type": "choice", "instructions": "What color is the ball?", "criteria": criteria},
        })["ball"]
        self.assertEqual(answer["choice"], "red")
        self.assertEqual(list(answer["probabilities"]), criteria)

    def test_choice_rejects_duplicate_list_labels(self):
        with self.assertRaisesRegex(ValidationError, "must be unique"):
            Choice(type="choice", instructions="Pick one", criteria=["refund", " refund "])

    def test_yes_no_and_negation(self):
        question = {"q": {"type": "noul", "instructions": "Is the box blue?"}}
        self.assertGreater(self.decide("The box is blue.", question)["q"]["noul"], 0.5)
        self.assertLess(self.decide("The box is not blue.", question)["q"]["noul"], 0.5)
        self.assertLess(self.decide("The box is empty.", question)["q"]["answer_confidence"], 0.55)

    def test_score_uses_zero_based_index(self):
        answers = self.decide({"condition": "Excellent"}, {
            "rating": {"type": "score", "instructions": "How would you rate the condition?",
                       "criteria": ["Poor", "Average", "Excellent"]},
        })
        self.assertEqual(answers["rating"]["score"], 2)


if __name__ == "__main__":
    unittest.main()
