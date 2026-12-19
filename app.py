import streamlit as st

from modules.pdf_processor import (
    extract_text_from_pdf,
    create_chunks
)

from modules.vector_store import (
    build_vector_store,
    save_vector_store
)

from modules.rag_engine import answer_question
from modules.exercise_generator import (
    generate_exercise,
    generate_adaptive_exercise
)
from modules.answer_evaluator import evaluate_answer


# =====================================================
# CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="ENIG AI Adaptive Learning",
    page_icon="🎓",
    layout="centered"
)


# =====================================================
# SESSION STATE
# =====================================================

defaults = {
    "course_processed": False,
    "course_text": "",
    "course_pages": [],
    "course_name": "",
    "current_exercise": "",
    "exercise_topic": "",
    "exercise_difficulty": "medium",
    "evaluations": [],
    "last_evaluation": None,
    "question_answer": None,
    "exercise_sources": []
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =====================================================
# HEADER
# =====================================================

st.title("🎓 ENIG AI Adaptive Learning")
st.subheader("Your Personal AI Learning Assistant")

st.write(
    "Upload your course, practice with AI-generated exercises, "
    "understand your mistakes and improve your knowledge."
)

st.divider()


# =====================================================
# STEP 1 — UPLOAD COURSE
# =====================================================

st.header("1. 📚 Upload Your Course")

pdf_file = st.file_uploader(
    "Choose your course PDF",
    type=["pdf"],
    key="course_uploader"
)

if pdf_file is not None:

    st.success(f"Selected file: {pdf_file.name}")

    if st.button(
        "Processing  Course ",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner("Reading your course..."):

                pages = extract_text_from_pdf(
                    pdf_file.getvalue()
                )

            if not pages:
                st.error("No readable text found in this PDF.")
                st.stop()

            course_text = "\n".join(
                page["text"] for page in pages
            )

            with st.spinner("Preparing course content..."):

                chunks = create_chunks(pages)

            if not chunks:
                st.error("Could not create course sections.")
                st.stop()

            with st.spinner("Creating AI knowledge base..."):

                vector_store = build_vector_store(chunks)

            if not vector_store:
                st.error("Could not create the vector store.")
                st.stop()

            save_vector_store(vector_store)

            # Save course information

            st.session_state.course_text = course_text
            st.session_state.course_pages = pages
            st.session_state.course_name = pdf_file.name
            st.session_state.course_processed = True

            # Reset previous learning session

            st.session_state.current_exercise = ""
            st.session_state.exercise_topic = ""
            st.session_state.evaluations = []
            st.session_state.last_evaluation = None
            st.session_state.question_answer = None
            st.session_state.exercise_sources = []

            # Generate first exercise

            with st.spinner("AI is preparing your first exercise..."):

                result = generate_exercise(
                    topic="notions principales du cours",
                    difficulty="medium",
                    language="fr"
                )

            if result.get("success"):

                st.session_state.current_exercise = (
                    result.get("exercise", "")
                )

                st.session_state.exercise_topic = (
                    result.get("topic", "Notions principales du cours")
                )

                st.session_state.exercise_difficulty = (
                    result.get("difficulty", "medium")
                )

                st.session_state.exercise_sources = (
                    result.get("sources", [])
                )

                st.success("Course processed and exercise generated!")

            else:

                st.warning(
                    "Your course is ready, but the first exercise "
                    "could not be generated. You can try again below."
                )

            st.rerun()

        except Exception as e:

            st.error(f"Processing error: {e}")


# =====================================================
# COURSE STATUS
# =====================================================

if st.session_state.course_processed:

    st.success(
        f"Course ready: {st.session_state.course_name}"
    )

    st.caption(
        f"{len(st.session_state.course_pages)} pages processed"
    )

    st.divider()


# =====================================================
# STEP 2 — EXERCISE
# =====================================================

if st.session_state.course_processed:

    st.header("2. 📝 Your Exercise")

    if st.session_state.current_exercise:

        st.markdown(
            st.session_state.current_exercise
        )

        st.caption(
            f"Topic: {st.session_state.exercise_topic} "
            f"| Difficulty: {st.session_state.exercise_difficulty}"
        )

        st.divider()

        # =================================================
        # STEP 3 — STUDENT ANSWER
        # =================================================

        st.header("3. ✍️ Your Answer")

        with st.form("answer_form"):

            student_answer = st.text_area(
                "Solve the exercise here:",
                placeholder="Write your solution and explain your reasoning...",
                height=200
            )

            submit_answer = st.form_submit_button(
                "Submit My Answer",
                type="primary",
                use_container_width=True
            )

        if submit_answer:

            if not student_answer.strip():

                st.warning("Please write your answer first.")

            else:

                try:

                    with st.spinner(
                        "AI is evaluating your solution..."
                    ):

                        evaluation_result = evaluate_answer(
                            st.session_state.current_exercise,
                            student_answer,
                            language="fr"
                        )

                    evaluation = evaluation_result.get(
                        "evaluation",
                        evaluation_result
                    )

                    st.session_state.last_evaluation = evaluation

                    score = evaluation.get("score")

                    # Save evaluation only once per submission

                    if score is not None:

                        st.session_state.evaluations.append({
                            "topic": st.session_state.exercise_topic,
                            "score": score
                        })

                    st.success("Your answer has been evaluated!")

                except Exception as e:

                    st.error(f"Evaluation error: {e}")

        # =================================================
        # STEP 4 — CORRECTION
        # =================================================

        if st.session_state.last_evaluation:

            evaluation = st.session_state.last_evaluation

            st.divider()

            st.header("4. 📊 Your Correction")

            score = evaluation.get("score")

            if score is not None:

                st.metric(
                    "Your Score",
                    f"{score}/20"
                )

            feedback = evaluation.get("feedback")

            if feedback:
                st.info(feedback)

            sections = [
                ("correct_points", "✅ What You Did Correctly"),
                ("errors", "❌ Your Mistakes"),
                ("missing_points", "📌 What Is Missing"),
                ("improvements", "💡 How to Improve")
            ]

            for key, title in sections:

                items = evaluation.get(key, [])

                if items:

                    st.subheader(title)

                    for item in items:
                        st.write(f"- {item}")

            st.caption(
                "AI correction is an estimate. "
                "Always verify mathematical reasoning with your course."
            )

            st.divider()

            # =================================================
            # STEP 5 — PERSONALIZED EXERCISE
            # =================================================

            st.header("5. 🎯 Your Personalized Exercise")

            st.write(
                "Based on your previous answers, "
                "AI will identify topics that need more practice "
                "and prepare a new exercise."
            )

            if st.button(
                "Generate My Next Exercise",
                type="primary",
                use_container_width=True
            ):

                try:

                    with st.spinner(
                        "AI is analyzing your performance..."
                    ):

                        result = generate_adaptive_exercise(
                            st.session_state.evaluations,
                            language="fr"
                        )

                    if result.get("success"):

                        st.session_state.current_exercise = (
                            result.get("exercise", "")
                        )

                        st.session_state.exercise_topic = (
                            result.get("topic", "Personalized exercise")
                        )

                        st.session_state.exercise_difficulty = (
                            result.get("difficulty", "medium")
                        )

                        st.session_state.exercise_sources = (
                            result.get("sources", [])
                        )

                        st.session_state.last_evaluation = None

                        st.success(
                            "Your new personalized exercise is ready!"
                        )

                        st.rerun()

                    else:

                        st.error(
                            result.get(
                                "message",
                                "Could not generate the next exercise."
                            )
                        )

                except Exception as e:

                    st.error(
                        f"Adaptive learning error: {e}"
                    )

    else:

        st.info("No exercise is available yet.")

        if st.button("Generate First Exercise"):

            try:

                with st.spinner("Generating your exercise..."):

                    result = generate_exercise(
                        topic="notions principales du cours",
                        difficulty="medium",
                        language="fr"
                    )

                if result.get("success"):

                    st.session_state.current_exercise = (
                        result.get("exercise", "")
                    )

                    st.session_state.exercise_topic = (
                        result.get("topic", "Notions principales du cours")
                    )

                    st.session_state.exercise_difficulty = (
                        result.get("difficulty", "medium")
                    )

                    st.session_state.exercise_sources = (
                        result.get("sources", [])
                    )

                    st.rerun()

                else:

                    st.error(
                        result.get(
                            "message",
                            "Exercise generation failed."
                        )
                    )

            except Exception as e:

                st.error(f"Generation error: {e}")


# =====================================================
# STEP 6 — ASK QUESTIONS ABOUT THE COURSE
# =====================================================

st.divider()

st.header("💬 Ask Your Course")

st.write(
    "Do you have a question about a definition, "
    "theorem or concept in your uploaded course? Ask AI here."
)

if not st.session_state.course_processed:

    st.info("Upload and process your course to use the AI Assistant.")

else:

    with st.form("course_question_form"):

        question = st.text_input(
            "Your question",
            placeholder="Example: What is a measurable space?"
        )

        ask_button = st.form_submit_button(
            "Ask AI",
            type="primary"
        )

    if ask_button:

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            try:

                with st.spinner("Searching your course..."):

                    result = answer_question(
                        question,
                        top_k=3,
                        language="fr"
                    )

                st.session_state.question_answer = result

            except Exception as e:

                st.error(f"AI Assistant error: {e}")

    if st.session_state.question_answer:

        st.subheader("🤖 AI Answer")

        st.markdown(
            st.session_state.question_answer.get(
                "answer",
                "No answer generated."
            )
        )

        sources = st.session_state.question_answer.get(
            "sources",
            []
        )

        if sources:

            with st.expander("Course Sources"):

                for source in sources:

                    st.write(
                        f"Page {source['page']} "
                        f"| Similarity: {source['score']}"
                    )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "ENIG AI Adaptive Learning | Powered by Qwen2.5:3B"
)