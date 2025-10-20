## **Key Features:**

1. **Multiple AI Backends:**
   - **Ollama** (local, free, private)
   - **OpenAI** (GPT-4o)
   - **Anthropic Claude** (Claude Sonnet)

2. **Comprehensive QA Analysis:**
   - Grammar & punctuation
   - Technical writing standards
   - Terminology accuracy
   - Style & consistency
   - Naturalness & readability

3. **Output Formats:**
   - Excel (.xlsx)
   - CSV (.csv)

## **Installation:**

```bash
pip install pandas openpyxl anthropic openai requests
```

## **Usage Examples:**

### **1. Using Ollama (Local, Free):**
```bash
# First, install Ollama from https://ollama.ai
# Pull a model: ollama pull gemma3n

python translation_qa.py --backend ollama --input translations.json --output qa_report.xlsx
```

### **2. Using OpenAI:**
```bash
export OPENAI_API_KEY="your-api-key"
python translation_qa.py --backend openai --model gpt-4o --input translations.json
```

### **3. Using Claude:**
```bash
export ANTHROPIC_API_KEY="your-api-key"
python translation_qa.py --backend claude --input translations.json
```

## **Input Format (JSON):**

Create a file like `translations.json`:

```json
{
  "source_text": "Click the Save button to save your changes.",
  "translations": {
    "de": "Klicken Sie auf die Schaltfläche Speichern, um Ihre Änderungen zu speichern.",
    "es": "Haga clic en el botón Guardar para guardar sus cambios.",
    "fr": "Cliquez sur le bouton Enregistrer pour enregistrer vos modifications.",
    "ja": "保存ボタンをクリックして変更を保存します。",
    "zh-TW": "點擊儲存按鈕以儲存您的變更。"
  }
}
```

## **Output (Excel/CSV):**
The report includes:
- Language
- Original Text
- Issue Type
- Description
- Suggested Correction
- Improved Version