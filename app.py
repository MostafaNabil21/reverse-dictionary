import streamlit as st

from rag import find_words

st.set_page_config(page_title="WordFinder", page_icon="🔎", layout="centered")

st.title("WordFinder")
st.subheader("Find the word you're looking for.")
st.caption("Describe a feeling, concept, idea, or situation. Let AI find the words.")

EXAMPLES = [
    "the fear of being in small enclosed spaces",
    "a sentimental longing for the past",
    "understanding and sharing another person's feelings",
]

# Example buttons fill the text box
if "query" not in st.session_state:
    st.session_state.query = ""

cols = st.columns(len(EXAMPLES))
for col, example in zip(cols, EXAMPLES):
    if col.button(example, use_container_width=True):
        st.session_state.query = example

query = st.text_area(
    "DESCRIBE WHAT YOU MEAN",
    key="query",
    height=100,
    placeholder="e.g. a word for being afraid of heights",
)

if st.button("Find my word →", type="primary"):
    try:
        with st.spinner("Searching the dictionary..."):
            result = find_words(query)
    except ValueError as e:
        st.warning(str(e))
        st.stop()
    except Exception:
        st.error("Something went wrong. Please try again in a moment.")
        st.stop()

    if not result["llm_used"]:
        st.info("AI explanations are unavailable right now. Showing raw search results.")

    if result.get("interpreted_as"):
        st.caption(f"Understood as: {result['interpreted_as']}")
    if result["no_good_match"]:
        st.warning("No good match found in the dictionary.")
        if result["summary"]:
            st.caption(f"AI note (not from the dictionary): {result['summary']}")
        st.stop()

    if result["summary"]:
        st.success(result["summary"])

    st.markdown("### Possible matches")
    for i, m in enumerate(result["matches"]):
        with st.container(border=True):
            title = ", ".join(m["lemmas"])
            st.markdown(f"#### {title}")
            if i == 0 and result["llm_used"]:
                st.markdown(":green[Best match]")
            st.caption(f"part of speech: {m['pos']}")
            if m.get("category") in ("slang", "loanword"):
                st.caption(
                    f"{m['category']} · source: {m.get('source', 'dictionary')} · "
                    f"language: {m.get('language', 'English')}"
                )
            if m.get("confidence") == "medium":
                st.caption("Close, but not an exact fit")
            st.write(m["definition"])
            if m["examples"]:
                st.markdown(f"*Example: {m['examples'][0]}*")
            if m["reason"]:
                st.markdown(f"**Why it fits:** {m['reason']}")
            if m["difference"] and len(result["matches"]) > 1:
                st.markdown(f"**How it differs:** {m['difference']}")
