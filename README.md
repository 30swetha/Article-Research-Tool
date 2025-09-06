
# Article & PDF Summarization Tool 📝

This is a Streamlit-based application designed to make reading, understanding, and summarizing large amounts of text easy.
Whether it’s news articles, research papers, or PDFs, this tool helps you quickly extract meaningful insights without spending hours reading.
It uses state-of-the-art NLP models like BART for summarization, HuggingFace embeddings, and FAISS for efficient document search and retrieval.

# Demo Video

https://youtu.be/l-ZbsbTf1EQ

<img width="1877" height="840" alt="Screenshot 2025-09-06 192937" src="https://github.com/user-attachments/assets/45f755ad-ebf3-4bd1-a703-cb4c918a4d5f" />

# What It Can Do

### Article Research Tool

* Enter multiple URLs and fetch article content.
* Automatically split articles into smaller chunks.
* Ask questions about the content or get a summary.
* Shows the sources of the information.

### PDF Summarization Tool

* Upload any PDF document.
* Extracts the text from the PDF.
* Summarizes the content for quick reading.
* Shows a preview of the original text.

---

## How to Use

1. Clone this project to your computer:

```
git clone https://github.com/yourusername/article-pdf-tool.git
cd article-pdf-tool
```

2. Install the required packages:

```
pip install -r requirements.txt
```

3. Download the SpaCy language model:

```
python -m spacy download en_core_web_md
```

4. Run the app:

```
streamlit run app.py
```

5. Choose the tool from the sidebar and follow instructions:

   * **Article Research Tool** → Enter URLs and process them.
   * **PDF Summarization Tool** → Upload PDF and click summarize.

---

## Tips

* Use URLs that start with `http://` or `https://`.
* PDFs should be clear and readable.
* In the Article Tool, type `summarize` in your question to get a summary.

---

## Dependencies

* Streamlit
* Transformers
* LangChain
* FAISS
* PyPDF2
* SpaCy
* Certifi
* Pickle

---

## Author

Swetha.S
https://github.com/30swetha



