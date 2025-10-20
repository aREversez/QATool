#!/usr/bin/env python3
"""
Translation Quality Assessment Tool
Supports multiple AI backends: Ollama, OpenAI, Anthropic Claude
"""

import json
import os
import sys
from typing import List, Dict, Optional
from pathlib import Path
import pandas as pd
from dataclasses import dataclass, asdict
import argparse

# Install required packages:
# pip install pandas openpyxl anthropic openai requests

@dataclass
class QAIssue:
    """Data class for QA issues"""
    language: str
    original_text: str
    problematic_text: str
    issue_type: str
    description: str
    improved_version: str


class AIBackend:
    """Base class for AI backends"""
    
    def analyze_translation(self, source_lang: str, target_lang: str, 
                          source_text: str, translated_text: str) -> List[QAIssue]:
        raise NotImplementedError


class OllamaBackend(AIBackend):
    """Ollama backend for local LLM"""
    
    def __init__(self, model: str = "gemma3n", base_url: str = "http://localhost:11434"):
        import requests
        self.model = model
        self.base_url = base_url
        self.session = requests.Session()
        
    def analyze_translation(self, source_lang: str, target_lang: str,
                          source_text: str, translated_text: str) -> List[QAIssue]:
        prompt = self._build_prompt(source_lang, target_lang, source_text, translated_text)
        
        try:
            response = self.session.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "format": "json"
                },
                timeout=600
            )
            response.raise_for_status()
            result = response.json()
            return self._parse_response(result["response"], target_lang, source_text)
        except Exception as e:
            print(f"Error with Ollama: {e}")
            return []
    
    def _build_prompt(self, source_lang: str, target_lang: str, 
                     source_text: str, translated_text: str) -> str:
        return f"""You are a professional technical writing QA expert. Analyze the translation quality.

Source Language: {source_lang}
Target Language: {target_lang}

Source Text:
{source_text}

Translated Text:
{translated_text}

Perform a comprehensive QA assessment focusing on:
1. Technical writing standards (clarity, consistency, formality, terminology accuracy)
2. Grammar, spelling, and punctuation correctness
3. Naturalness and readability in the target language

Return ONLY a JSON array of issues found. Each issue should have:
- original_text: The corresponding part from the SOURCE text that relates to this issue
- problematic_text: The specific problematic part from the TRANSLATED text
- issue_type: (grammar/punctuation/style/terminology/typo/consistency/clarity)
- description: Clear description of the issue and what should be corrected
- improved_version: The corrected version of the problematic part only

If no issues found, return an empty array [].

Example format:
[
  {{
    "original_text": "Click the button",
    "problematic_text": "die Schaltfläche klicken Sie",
    "issue_type": "grammar",
    "description": "Word order is incorrect in German. Should be 'klicken Sie auf die Schaltfläche'",
    "improved_version": "klicken Sie auf die Schaltfläche"
  }}
]

Return ONLY the JSON array, no other text:"""

    def _parse_response(self, response: str, language: str, original: str) -> List[QAIssue]:
        try:
            # Try to extract JSON from response
            response = response.strip()
            if not response.startswith('['):
                # Try to find JSON in the response
                start = response.find('[')
                end = response.rfind(']') + 1
                if start != -1 and end > start:
                    response = response[start:end]
            
            issues_data = json.loads(response)
            
            if not issues_data:  # Empty array means no issues
                return []
                
            return [
                QAIssue(
                    language=language,
                    original_text=issue.get("original_text", ""),
                    problematic_text=issue.get("problematic_text", ""),
                    issue_type=issue.get("issue_type", "unknown"),
                    description=issue.get("description", ""),
                    improved_version=issue.get("improved_version", "")
                )
                for issue in issues_data
            ]
        except json.JSONDecodeError as e:
            print(f"Failed to parse JSON response: {e}")
            print(f"Response was: {response[:200]}...")
            return []


class OpenAIBackend(AIBackend):
    """OpenAI API backend"""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4o"):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
        self.model = model
        
    def analyze_translation(self, source_lang: str, target_lang: str,
                          source_text: str, translated_text: str) -> List[QAIssue]:
        prompt = self._build_prompt(source_lang, target_lang, source_text, translated_text)
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a professional technical writing QA expert."},
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.3
            )
            
            content = response.choices[0].message.content
            if not content:
                return []
            result = json.loads(content)
            return self._parse_response(result, target_lang, source_text)
        except Exception as e:
            print(f"Error with OpenAI: {e}")
            return []
    
    def _build_prompt(self, source_lang: str, target_lang: str,
                     source_text: str, translated_text: str) -> str:
        return f"""Analyze the translation quality of this technical content.

Source Language: {source_lang}
Target Language: {target_lang}

Source Text:
{source_text}

Translated Text:
{translated_text}

Assess for:
- Technical writing standards (clarity, consistency, formality, terminology)
- Grammar, spelling, punctuation
- Naturalness and readability

Return JSON with "issues" array. Each issue needs:
- original_text (corresponding part from source text)
- problematic_text (problematic part from translated text)
- issue_type (grammar/punctuation/style/terminology/typo/consistency/clarity)
- description (issue description and what should be corrected)
- improved_version (corrected version of problematic part only)

If no issues, return {{"issues": []}}"""

    def _parse_response(self, response: Dict, language: str, original: str) -> List[QAIssue]:
        issues_data = response.get("issues", [])
        
        if not issues_data:
            return []
            
        return [
            QAIssue(
                language=language,
                original_text=issue.get("original_text", ""),
                problematic_text=issue.get("problematic_text", ""),
                issue_type=issue.get("issue_type", "unknown"),
                description=issue.get("description", ""),
                improved_version=issue.get("improved_version", "")
            )
            for issue in issues_data
        ]


class ClaudeBackend(AIBackend):
    """Anthropic Claude API backend"""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "claude-sonnet-4-20250514"):
        import anthropic
        self.client = anthropic.Anthropic(api_key=api_key or os.getenv("ANTHROPIC_API_KEY"))
        self.model = model
        
    def analyze_translation(self, source_lang: str, target_lang: str,
                          source_text: str, translated_text: str) -> List[QAIssue]:
        prompt = self._build_prompt(source_lang, target_lang, source_text, translated_text)
        
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=4096,
                temperature=0.3,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            
            text_blocks = [block.text for block in response.content if block.type == "text"]
            if not text_blocks:
                raise ValueError("No text content in Claude response.")
            result = json.loads(text_blocks[0])
            # result = json.loads(response.content[0].text)
            return self._parse_response(result, target_lang, source_text)
        except Exception as e:
            print(f"Error with Claude: {e}")
            return []
    
    def _build_prompt(self, source_lang: str, target_lang: str,
                     source_text: str, translated_text: str) -> str:
        return f"""Analyze this technical translation for quality issues.

Source Language: {source_lang}
Target Language: {target_lang}

Source Text:
{source_text}

Translated Text:
{translated_text}

Evaluate based on:
1. Technical writing standards (clarity, consistency, formality, terminology)
2. Grammar, spelling, punctuation
3. Natural readability in target language

Return ONLY valid JSON with this structure:
{{
  "issues": [
    {{
      "original_text": "corresponding part from source text",
      "problematic_text": "problematic part from translated text",
      "issue_type": "grammar|punctuation|style|terminology|typo|consistency|clarity",
      "description": "description of issue and what should be corrected",
      "improved_version": "corrected version of problematic part only"
    }}
  ]
}}

If perfect, return: {{"issues": []}}"""

    def _parse_response(self, response: Dict, language: str, original: str) -> List[QAIssue]:
        issues_data = response.get("issues", [])
        
        if not issues_data:
            return []
            
        return [
            QAIssue(
                language=language,
                original_text=issue.get("original_text", ""),
                problematic_text=issue.get("problematic_text", ""),
                issue_type=issue.get("issue_type", "unknown"),
                description=issue.get("description", ""),
                improved_version=issue.get("improved_version", "")
            )
            for issue in issues_data
        ]


class TranslationQATool:
    """Main QA tool"""
    
    SUPPORTED_LANGUAGES = {
        "de": "German",
        "es": "Spanish", 
        "fr": "French",
        "it": "Italian",
        "nl": "Dutch",
        "pt": "Portuguese",
        "ja": "Japanese",
        "ko": "Korean",
        "zh-TW": "Traditional Chinese (Taiwan)"
    }
    
    def __init__(self, backend: AIBackend, source_lang: str = "en"):
        self.backend = backend
        self.source_lang = source_lang
        self.all_issues: List[QAIssue] = []
        
    def analyze_translations(self, translations: Dict[str, str], source_text: str):
        """
        Analyze multiple translations
        
        Args:
            translations: Dict mapping language code to translated text
            source_text: Original source text
        """
        print(f"Analyzing translations for: {source_text[:50]}...")
        
        for lang_code, translated_text in translations.items():
            if lang_code not in self.SUPPORTED_LANGUAGES:
                print(f"Warning: {lang_code} not in supported languages, skipping")
                continue
                
            lang_name = self.SUPPORTED_LANGUAGES[lang_code]
            print(f"  Checking {lang_name}...")
            
            issues = self.backend.analyze_translation(
                source_lang=self.source_lang,
                target_lang=lang_name,
                source_text=source_text,
                translated_text=translated_text
            )
            
            if issues:
                print(f"    Found {len(issues)} issue(s)")
                self.all_issues.extend(issues)
            else:
                print(f"    No issues found")
    
    def generate_report(self, output_file: str = "qa_report.xlsx"):
        """Generate QA report"""
        if not self.all_issues:
            print("No issues found. Creating empty report.")
            df = pd.DataFrame(columns=[
                "Language", "Original Text", "Problematic Text", "Issue Type", 
                "Description", "Improved Version"
            ])
        else:
            data = [asdict(issue) for issue in self.all_issues]
            df = pd.DataFrame(data)
            # Reorder columns
            df = df[["language", "original_text", "problematic_text", "issue_type", 
                    "description", "improved_version"]]
            df.columns = ["Language", "Original Text", "Problematic Text", "Issue Type", 
                         "Description", "Improved Version"]
        
        # Save report
        if output_file.endswith('.csv'):
            df.to_csv(output_file, index=False, encoding='utf-8-sig')
        else:
            df.to_excel(output_file, index=False, engine='openpyxl')
        
        print(f"\n✓ QA Report generated: {output_file}")
        print(f"  Total issues found: {len(self.all_issues)}")
        
        if self.all_issues:
            issue_summary = df.groupby(['Language', 'Issue Type']).size()
            print("\nIssue Summary:")
            print(issue_summary)


def main():
    parser = argparse.ArgumentParser(description="Translation QA Tool with AI")
    parser.add_argument("--backend", choices=["ollama", "openai", "claude"], 
                       default="ollama", help="AI backend to use")
    parser.add_argument("--model", help="Model name (e.g., gemma3n, gpt-4o, claude-sonnet-4-20250514)")
    parser.add_argument("--source-lang", default="en", help="Source language code")
    parser.add_argument("--output", default="qa_report.xlsx", 
                       help="Output file (.xlsx or .csv)")
    parser.add_argument("--input", help="Input JSON file with translations")
    
    args = parser.parse_args()
    
    # Initialize backend
    print(f"Initializing {args.backend} backend...")
    
    if args.backend == "ollama":
        backend = OllamaBackend(model=args.model or "gemma3n")
    elif args.backend == "openai":
        backend = OpenAIBackend(model=args.model or "gpt-4o")
    elif args.backend == "claude":
        backend = ClaudeBackend(model=args.model or "claude-sonnet-4-20250514")
    
    # Initialize QA tool
    qa_tool = TranslationQATool(backend, source_lang=args.source_lang)
    
    # Load translations from file or use example
    if args.input:
        with open(args.input, 'r', encoding='utf-8') as f:
            data = json.load(f)
            source_text = data.get("source_text", "")
            translations = data.get("translations", {})
    else:
        # Example usage
        print("\nNo input file specified. Using example data...")
        print("Create a JSON file with this format:")
        print("""
{
  "source_text": "Click the button to start the installation process.",
  "translations": {
    "de": "Klicken Sie auf die Schaltfläche, um den Installationsvorgang zu starten.",
    "es": "Haga clic en el botón para iniciar el proceso de instalación.",
    "fr": "Cliquez sur le bouton pour démarrer le processus d'installation."
  }
}
        """)
        
        source_text = "Click the button to start the installation process."
        translations = {
            "de": "Klicken Sie auf die Schaltfläche, um den Installationsvorgang zu starten.",
            "es": "Haga clic en el botón para iniciar el proceso de instalación.",
        }
    
    # Analyze translations
    qa_tool.analyze_translations(translations, source_text)
    
    # Generate report
    qa_tool.generate_report(args.output)
    print(f"\n✓ Done! Check {args.output} for results.")


if __name__ == "__main__":
    main()
