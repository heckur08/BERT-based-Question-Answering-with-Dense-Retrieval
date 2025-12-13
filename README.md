# NLP-based Question Answering using BERT (Hugging Face)

This project demonstrates how to build a Question Answering (QA) system using **Hugging Face Transformers** with a **BERT** model fine‑tuned on the SQuAD dataset.  
It can be integrated into applications such as chatbots, smart assistants, or information retrieval systems.

---

## Features
- Ask questions based on **PDF documents** or **plain text**.
- Utilizes `bert-large-uncased-whole-word-masking-finetuned-squad`.
- Requires no model training — downloads pretrained weights automatically.

---

## How to Use

### 1. Answer Questions from a PDF  
Use: `searchAnswerPDF.py`

Configure:
```python
question = 'What is life expectancy of kompsat-3?'
pdf_path = 'D:\\Projects\\bhoonidhi\\kompsat.pdf'
model_path = 'D:\\Projects\\bhoonidhi\\'
```

---

### 2. Answer Questions from Raw Text  
Use: `searchAnswerText.py`

Configure:
```python
question = 'What is life expectancy of kompsat-3?'
text = """KOMPSAT-3 is a high performance remote sensing satellite...
and the life time of more than 7 years is expected."""
model_path = 'D:\\Projects\\bhoonidhi\\'
```

---

## Installation Requirements
Install the following:

- `torch`
- `transformers`
- `PyPDF2`

Download the model automatically or manually place all required files into a folder named:

```
bert-large-uncased-whole-word-masking-finetuned-squad
```

Model link:  
https://huggingface.co/bert-large-uncased-whole-word-masking-finetuned-squad/tree/main

---

## Code Walkthrough

### Importing Hugging Face Components
```python
from transformers import BertForQuestionAnswering, BertTokenizer
```

### Initializing Model + Tokenizer
```python
model = BertForQuestionAnswering.from_pretrained('bert-large-uncased-whole-word-masking-finetuned-squad')
tokenizer = BertTokenizer.from_pretrained('bert-large-uncased-whole-word-masking-finetuned-squad')
```

### Tokenizing Question + Context
```python
input_ids = tokenizer.encode(question, text)
tokens = tokenizer.convert_ids_to_tokens(input_ids)
```

### Running the Model
```python
output = model(torch.tensor([input_ids]), token_type_ids=torch.tensor([segment_ids]))
```

### Extracting the Answer
```python
answer_start = torch.argmax(output.start_logits)
answer_end = torch.argmax(output.end_logits)

answer = " ".join(tokens[answer_start:answer_end+1])
```

---

## Example Output

**Context:**  
“KOMPSAT‑3 ... life time of more than 7 years is expected.”

**Question:**  
*What is life expectancy of kompsat‑3?*

**Answer:**  
*More than 7 years.*

---

## License
This project is intended for educational and research use.

