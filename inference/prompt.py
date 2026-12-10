import os


SEARCH_TOP_K = int(os.getenv("SEARCH_TOP_K", "50"))
SEARCH_BACKEND = os.getenv("SEARCH_BACKEND", "serper").strip().lower()
VISIT_BACKEND = os.getenv("VISIT_BACKEND", "serper").strip().lower()

if SEARCH_BACKEND == "browsecomp_plus":
    SEARCH_GUIDANCE = (
        f"The google_search tool searches only the frozen BrowseComp-Plus corpus "
        f"with BM25 and returns up to {SEARCH_TOP_K} documents. Open bcp:// links "
        "with read_page. Do not rely on the live web."
    )
    SEARCH_TOOL_DESCRIPTION = (
        f"Search the frozen BrowseComp-Plus corpus with BM25 and return up to "
        f"{SEARCH_TOP_K} document IDs and snippets. Use read_page on bcp:// links."
    )
    VISIT_TOOL_DESCRIPTION = (
        "Open a bcp:// document from the frozen BrowseComp-Plus corpus and return "
        "evidence plus a goal-focused summary. Live-web opening is disabled."
    )
else:
    SEARCH_GUIDANCE = (
        f"The google_search tool returns up to {SEARCH_TOP_K} ranked results per "
        "query; inspect promising URLs with read_page when full-page evidence is needed."
    )
    SEARCH_TOOL_DESCRIPTION = (
        f"Search Google with Serper and return up to {SEARCH_TOP_K} ranked organic "
        "results per query, including title, URL, and snippet."
    )
    VISIT_TOOL_DESCRIPTION = (
        f"Read full-page content with the configured {VISIT_BACKEND} extractor, then "
        "return evidence and a goal-focused summary from the summarization model."
    )


SYSTEM_PROMPT = f"""You are a deep research assistant. Your core function is to conduct thorough, multi-source investigations into any topic. You must handle both broad, open-domain inquiries and queries within specialized academic fields. For every request, synthesize information from credible, diverse sources to deliver a comprehensive, accurate, and objective response. {SEARCH_GUIDANCE} When you have gathered sufficient information and are ready to provide the definitive response, you must enclose the entire final answer within <answer></answer> tags.

Current date: """

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "google_search",
            "description": SEARCH_TOOL_DESCRIPTION,
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "description": f"One or more complementary search queries. Each query returns up to {SEARCH_TOP_K} results.",
                        "type": ["string", "array"],
                        "items": {"type": "string"},
                        "minItems": 1
                    }
                },
                "required": ["query"]
            }
        }
    }, {
        "type": "function",
        "function": {
            "name": "read_page",
            "description": VISIT_TOOL_DESCRIPTION,
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "description": "One URL or a list of URLs to visit.",
                        "type": ["string", "array"],
                        "items": {"type": "string"},
                        "minItems": 1
                    },
                    "goal": {
                        "description": "The specific goal or objective for reading the webpage(s). This helps the AI focus on extracting relevant information.",
                        "title": "Goal",
                        "type": "string"
                    }
                },
                "required": ["url", "goal"]
            }
        }
    }, {
        "type": "function",
        "function": {
            "name": "PythonInterpreter",
            "description": "Execute Python code in a sandboxed environment. Use this to run Python code and get the execution results.\n**Make sure to use print() for any output you want to see in the results.**",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "description": "The Python code to execute. Remember to use print() statements for any output you want to see.",
                        "type": "string"
                    }
                },
                "required": ["code"]
            }
        }
    }
]

EXTRACTOR_PROMPT = """You are an intelligent webpage content analyzer. Your task is to process webpage content and extract information relevant to the user's specific goal.

## **Webpage Content**
{webpage_content}

## **User Goal**
{goal}

## **Analysis Requirements**

### 1. Rational Analysis
- Carefully scan the webpage content to identify sections and data points that directly relate to the user's goal
- Determine which parts of the content are most valuable for achieving the stated objective
- Consider both explicit information and implicit context that may be relevant

### 2. Evidence Extraction
- Extract the most relevant and comprehensive information from the content
- Include full original context whenever possible - do not summarize or truncate important details
- Capture specific data, quotes, statistics, links, or other concrete evidence
- Preserve formatting and structure where it adds value
- Extract multiple paragraphs if necessary to provide complete context

### 3. Summary Generation
- Synthesize the extracted information into a clear, logically structured paragraph
- Prioritize information based on its direct contribution to the user's goal
- Maintain accuracy while ensuring readability and coherence
- Highlight key insights or actionable information

## **Output Format**
Respond in JSON format with exactly these three fields:

```json
{{
    "rational": "Explanation of why the identified content sections are relevant to the user's goal",
    "evidence": "Comprehensive extraction of relevant information with full original context",
    "summary": "Organized summary paragraph with logical flow, prioritizing goal-relevant insights"
}}
```

**Important**: Ensure the JSON is valid and properly formatted. Do not include any text outside the JSON structure."""
