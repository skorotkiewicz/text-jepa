import unittest

import torch

from pydantic import ValidationError

from api import SystemOneRequest
from decision import Choice, DecisionModel, DecisionRequest, Encoder


class DecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = DecisionModel(Encoder())

    def decide(self, state, questions, **settings):
        payload = DecisionRequest.model_validate({
            "model": "jepa", "state": state, "questions": questions, **settings,
        })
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
        self.assertFalse(answers["ball"]["abstained"])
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
        unknown = self.decide("The box is empty.", question)["q"]
        self.assertTrue(unknown["abstained"])
        self.assertIsNone(unknown["noul"])
        self.assertAlmostEqual(unknown["probabilities"]["true"], 0.5, places=2)

    def test_abstains_for_near_ties_and_preserves_scores(self):
        state = "I was charged twice, please return the money."
        questions = {
            "intent": {"type": "choice", "instructions": "What does the customer want?",
                       "criteria": ["refund", "cancel", "information", "other"]},
            "urgency": {"type": "score", "instructions": "Rate urgency.",
                        "criteria": ["routine", "low", "moderate", "high", "critical"]},
            "sensitive": {"type": "noul", "instructions": "Is this a fraud/security issue?"},
        }
        answers = self.decide(state, questions)
        forced = self.decide(state, questions, min_margin=0)
        for key, answer in answers.items():
            with self.subTest(key=key):
                self.assertTrue(answer["abstained"])
                self.assertIsNone(answer[answer["type"]])
                self.assertLess(answer["margin"], 0.05)
                self.assertEqual(answer["action"]["act_probability"], 0.0)
                self.assertEqual(answer["probabilities"], forced[key]["probabilities"])
                self.assertFalse(forced[key]["abstained"])
                self.assertIsNotNone(forced[key][answer["type"]])

    def test_optional_reranker_can_resolve_a_close_choice_and_counts_tokens(self):
        class Reranker:
            def score(self, state, labels):
                assert state == "I was charged twice, please return the money."
                assert labels == ["refund", "cancel", "information", "other"]
                return torch.tensor([4.0, -1.0, -1.0, -1.0]), 40

        request = DecisionRequest.model_validate({
            "model": "jepa", "state": "I was charged twice, please return the money.",
            "questions": {"intent": {"type": "choice", "instructions": "What does the customer want?",
                                     "criteria": ["refund", "cancel", "information", "other"]}},
        })
        result = DecisionModel(self.model.encoder, reranker=Reranker()).decide(request)
        self.assertEqual(result["answers"]["intent"]["choice"], "refund")
        self.assertEqual(result["usage"]["input_tokens"], self.model.decide(request)["usage"]["input_tokens"] + 40)

    def test_system_one_defaults_to_forced_answers(self):
        payload = {
            "model": "jepa", "state": "The box is empty.",
            "questions": {"box": {"type": "noul", "instructions": "Is the box blue?"}},
        }
        default = self.model.decide(SystemOneRequest.model_validate(payload))["answers"]["box"]
        self.assertFalse(default["abstained"])
        self.assertIsInstance(default["noul"], float)

        payload["min_margin"] = 0.05
        opted_in = self.model.decide(SystemOneRequest.model_validate(payload))["answers"]["box"]
        self.assertTrue(opted_in["abstained"])
        self.assertIsNone(opted_in["noul"])
        self.assertEqual(opted_in["probabilities"], default["probabilities"])

    def test_can_raise_abstention_threshold(self):
        answer = self.decide("The box is blue.", {
            "color": {"type": "choice", "instructions": "What color is the box?",
                      "criteria": ["red", "blue"]},
        }, min_margin=1)["color"]
        self.assertTrue(answer["abstained"])
        self.assertIsNone(answer["choice"])

    def test_rejects_out_of_range_threshold(self):
        for threshold in (-0.01, 1.01, float("nan"), True):
            with self.subTest(threshold=threshold), self.assertRaises(ValidationError):
                DecisionRequest(model="jepa", state="The box is blue.", questions={
                    "blue": {"type": "noul", "instructions": "Is the box blue?"},
                }, min_margin=threshold)

    def test_score_uses_zero_based_index(self):
        answers = self.decide({"condition": "Excellent"}, {
            "rating": {"type": "score", "instructions": "How would you rate the condition?",
                       "criteria": ["Poor", "Average", "Excellent"]},
        })
        self.assertEqual(answers["rating"]["score"], 2)


if __name__ == "__main__":
    unittest.main()
