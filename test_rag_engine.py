"""Offline regression checks for meeting-context retrieval (no Groq calls)."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.runnables import RunnableLambda

from core.rag_engine import (
    MAX_FULL_TRANSCRIPT_CHARS,
    RAG_SYSTEM_PROMPT,
    build_rag_chain,
    retrieve_long_transcript_context,
)


class FakeVectorStore:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def similarity_search(self, query, k):
        self.calls.append((query, k))
        return self.results.get(query, [])[:k]


def doc(index, text):
    return SimpleNamespace(page_content=text, metadata={"chunk_index": index})


def prompt_echo_model():
    # Expose the assembled prompt to tests without making any external model call.
    return RunnableLambda(lambda prompt: prompt.to_string())


class RagRetrievalTests(unittest.TestCase):
    def test_short_meeting_uses_complete_transcript_for_simple_question(self):
        transcript = "Maya owns the launch plan. The launch date is May 12."
        with patch("core.rag_engine.get_llm", return_value=prompt_echo_model()), \
             patch("core.rag_engine.build_vector_store") as build_store:
            chain = build_rag_chain(transcript)
            assembled = chain.invoke("Who owns the launch plan?")

        self.assertIn(transcript, assembled)
        self.assertIn("Who owns the launch plan?", assembled)
        build_store.assert_not_called()

    def test_compound_task_question_retrieves_task_owner_and_deadline_facets(self):
        question = (
            "What are the assigned tasks, who is responsible for each, "
            "and what are their deadlines? Present the answer in a table."
        )
        task_doc = doc(12, "Prepare the mock-end service; Maya is responsible.")
        deadline_doc = doc(19, "Maya must finish the mock-end service by June 4.")
        general_doc = doc(2, "The team discussed the product launch.")
        store = FakeVectorStore({
            question: [general_doc],
            "assigned meeting tasks and action items": [task_doc],
            "who owns each task and who is responsible": [task_doc],
            "deadlines due dates and timing for each task": [deadline_doc],
        })

        context = retrieve_long_transcript_context(store, question)

        self.assertIn(task_doc.page_content, context)
        self.assertIn(deadline_doc.page_content, context)
        self.assertIn("mock-end", context)  # Retrieval preserves source wording; it does not invent corrections.
        self.assertEqual(len(store.calls), 4)
        self.assertEqual(store.calls[0][1], 8)
        self.assertTrue(all(k == 3 for _, k in store.calls[1:]))

    def test_simple_long_meeting_question_uses_similarity_retrieval(self):
        question = "What date is the product launch?"
        answer_doc = doc(5, "The launch is planned for May 12.")
        store = FakeVectorStore({question: [answer_doc]})
        context = retrieve_long_transcript_context(store, question)

        self.assertIn("May 12", context)
        self.assertEqual(store.calls, [(question, 8)])

    def test_absent_answer_keeps_explicit_no_hallucination_instruction(self):
        question = "What was the approved project budget?"
        store = FakeVectorStore({question: [doc(1, "The team discussed the launch schedule.")]})
        long_transcript = "x" * (MAX_FULL_TRANSCRIPT_CHARS + 1)

        with patch("core.rag_engine.get_llm", return_value=prompt_echo_model()), \
             patch("core.rag_engine.build_vector_store", return_value=store):
            chain = build_rag_chain(long_transcript)
            assembled = chain.invoke(question)

        self.assertIn("I could not find this information in the meeting transcript.", RAG_SYSTEM_PROMPT)
        self.assertIn("The team discussed the launch schedule.", assembled)
        self.assertNotIn("approved budget is", assembled.lower())


if __name__ == "__main__":
    unittest.main()
