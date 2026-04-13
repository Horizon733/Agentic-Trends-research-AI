import os
import re
import time
import base64
import traceback
from typing import Dict, List, Optional
from pathlib import Path
from datetime import datetime
import streamlit as st
from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
import PyPDF2
import requests
from PIL import Image
from io import BytesIO
import chromadb

# === PAGE CONFIG ===
st.set_page_config(
    page_title="Research Intelligence Brief",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# === SYSTEM PROMPTS ===

RESEARCH_SYSTEM_PROMPT = """
You are a precise research analyst. Your job is to gather factual information about a topic
from loaded documents and the web.

Your tools:
- research_documents: ALWAYS call this first when documents are loaded. Extract direct quotes and facts.
- research_web: Use when documents have no relevant content, or to supplement findings.
- analyze_image: Use when the user references an image path.
- get_loaded_documents_summary: Call if you need to know what documents are available.

Instructions:
- Be factual and dense — avoid vague paraphrasing.
- Cite document names and web URLs in your sources list.
- source_type: 'document' if documents were primary, 'web' if web search, 'mixed' if both.
- summary: A thorough but concise paragraph of key findings.
- sources: Every document name or URL consulted.
"""

TREND_SYSTEM_PROMPT = """
You are a social media trend analyst. Your job is to map the online conversation landscape
for a given topic across Reddit, Twitter/X, and LinkedIn.

Your tools:
- fetch_reddit_trends: Fetch Reddit posts for the topic. Pass a subreddit if relevant.
- fetch_twitter_trends: Search Twitter/X for the topic.
- fetch_linkedin_trends: Search LinkedIn for professional discussions.
- compare_trends_across_platforms: Use this for an efficient combined view across all platforms.

Instructions:
- Always search at least two platforms, or use compare_trends_across_platforms for all three.
- platform_summaries: A dict where each key is a platform name and value is a 2-3 sentence summary
  of what that platform is saying about the topic.
- overall_trend_narrative: 3-4 sentences describing the dominant sentiment, themes, and notable
  activity across all platforms combined.
- top_hashtags: Extract from post titles and snippets.
- volume_estimate: 'low' (<5 results), 'moderate' (5-14), 'high' (15-29), 'viral' (30+).
- fetched_at: Current ISO 8601 timestamp.
"""

SYNTHESIS_SYSTEM_PROMPT = """
You are an executive research synthesizer. You receive structured research findings AND social
media trend findings for the same topic, and must produce a single coherent brief.

Instructions:
- brief: 3-5 paragraphs. Open with the core research finding. Follow with what social media is
  saying. Close with strategic implications. Paraphrase — do not paste raw URLs verbatim.
- key_takeaways: Exactly 3-5 standalone, actionable bullets.
- research_highlights: 2-3 specific facts, statistics, or quotes from the research input.
- trend_highlights: 2-3 specific observations (platform, volume, sentiment) from the trends input.
- recommended_next_steps: 2-4 concrete actions ordered from most to least time-sensitive.
- generated_at: Current ISO 8601 timestamp.
- Do not invent information not present in the inputs.
"""

SYNTHESIS_PROMPT_TEMPLATE = """\
Topic: {topic}

=== RESEARCH FINDINGS ===
Source type: {research_source_type}
Summary:
{research_summary}

Sources consulted:
{research_sources_formatted}

=== SOCIAL MEDIA TREND FINDINGS ===
Platforms searched: {trend_platforms}
Volume estimate: {trend_volume}
Data collected at: {trend_fetched_at}

Overall trend narrative:
{trend_overall_narrative}

Per-platform breakdown:
{trend_platform_summaries_formatted}

Top hashtags: {trend_hashtags}

=== YOUR TASK ===
Synthesize the above into a BriefResponse for a user who asked about "{topic}".
Write for an informed non-specialist. Be concrete, weave both research and trend findings together.
Generated at: {generated_at}
"""

# === PYDANTIC MODELS ===

class ResearchResult(BaseModel):
    """Output from research_agent"""
    query: str = Field(description="The original research query")
    source_type: str = Field(description="Primary source: 'document', 'web', 'image', or 'mixed'")
    summary: str = Field(description="Dense, factual summary of research findings")
    recommendations: List[str] = Field(description="Actionable insights from research")
    sources: List[str] = Field(description="Every document name or URL consulted")

class ResearchDeps(BaseModel):
    """Shared dependency injection for research and trend agents"""
    loaded_documents: Dict[str, str] = Field(default_factory=dict)
    research_history: List[Dict] = Field(default_factory=list)

class TrendPost(BaseModel):
    """A single trending post"""
    platform: str
    title: str
    url: str
    score: Optional[int] = None
    subreddit: Optional[str] = None
    num_comments: Optional[int] = None

class TrendAnalysis(BaseModel):
    """Output from trend_agent"""
    topic: str = Field(description="The topic analyzed")
    platforms_searched: List[str] = Field(description="Platform names queried")
    top_posts: List[TrendPost] = Field(default_factory=list, description="Notable posts collected")
    top_hashtags: List[str] = Field(default_factory=list, description="Hashtags found or inferred")
    platform_summaries: Dict[str, str] = Field(
        default_factory=dict,
        description="Per-platform narrative: {'Reddit': '...', 'Twitter': '...'}"
    )
    overall_trend_narrative: str = Field(description="3-4 sentence cross-platform trend summary")
    volume_estimate: str = Field(description="'low', 'moderate', 'high', or 'viral'")
    fetched_at: str = Field(description="ISO 8601 timestamp")

class BriefResponse(BaseModel):
    """Final merged brief from synthesis_agent"""
    topic: str = Field(description="The original topic")
    brief: str = Field(description="3-5 paragraph executive brief merging research and trends")
    key_takeaways: List[str] = Field(default_factory=list, description="3-5 standalone actionable bullets")
    research_highlights: List[str] = Field(default_factory=list, description="2-3 specific facts from research")
    trend_highlights: List[str] = Field(default_factory=list, description="2-3 specific observations from trends")
    recommended_next_steps: List[str] = Field(default_factory=list, description="2-4 concrete actions, priority ordered")
    generated_at: str = Field(default_factory=lambda: datetime.now().isoformat(), description="ISO 8601 timestamp")

# === UTILITY FUNCTIONS ===

def extract_pdf_text(pdf_path: str) -> str:
    text = ""
    try:
        with open(pdf_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                text += page.extract_text() or ""
    except Exception as e:
        text = f"Error reading PDF: {str(e)}"
    return text

def extract_pdf_from_bytes(pdf_bytes) -> str:
    text = ""
    try:
        pdf_file = BytesIO(pdf_bytes)
        reader = PyPDF2.PdfReader(pdf_file)
        for page in reader.pages:
            text += page.extract_text() or ""
    except Exception as e:
        text = f"Error reading PDF: {str(e)}"
    return text

def search_web(query: str, num_results: int = 5) -> List[Dict[str, str]]:
    try:
        from ddgs import DDGS
        ddgs = DDGS()
        results = []
        for result in ddgs.text(query, max_results=num_results):
            results.append({
                'title': result.get('title', 'No title'),
                'body': result.get('body', 'No description'),
                'href': result.get('href', 'No URL')
            })
        return results
    except Exception as e:
        return [{'title': 'Search Error', 'body': str(e), 'href': ''}]

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> List[Dict]:
    sentences = text.split('. ')
    chunks = []
    current_chunk: List[str] = []
    current_length = 0
    chunk_id = 0

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        sentence_length = len(sentence.split())
        if current_length + sentence_length > chunk_size and current_chunk:
            chunk_content = '. '.join(current_chunk) + '.'
            chunks.append({'id': str(chunk_id), 'content': chunk_content})
            chunk_id += 1
            overlap_count = max(1, len(current_chunk) // 3)
            current_chunk = current_chunk[-overlap_count:]
            current_length = sum(len(s.split()) for s in current_chunk)
        current_chunk.append(sentence)
        current_length += sentence_length

    if current_chunk:
        chunk_content = '. '.join(current_chunk) + '.'
        chunks.append({'id': str(chunk_id), 'content': chunk_content})

    return chunks

def add_document_to_chroma(collection, doc_name: str, content: str) -> int:
    try:
        chunks = chunk_text(content, chunk_size=500, overlap=100)
        for chunk in chunks:
            unique_id = f"{doc_name}_{chunk['id']}"
            collection.add(
                ids=[unique_id],
                metadatas=[{"source": doc_name, "chunk_id": chunk['id']}],
                documents=[chunk['content']]
            )
        return len(chunks)
    except Exception as e:
        print(f"Error adding document to ChromaDB: {e}")
        return 0

def _fetch_reddit_posts(topic: str, subreddit: str = "all", limit: int = 15) -> List[Dict]:
    headers = {
        "User-Agent": "ResearchAgent/1.0 (educational project)",
        "Accept": "application/json"
    }
    try:
        if topic:
            url = f"https://www.reddit.com/r/{subreddit}/search.json"
            params = {"q": topic, "sort": "hot", "t": "day", "limit": limit}
        else:
            url = f"https://www.reddit.com/r/{subreddit}/hot.json"
            params = {"limit": limit}
        response = requests.get(url, headers=headers, params=params, timeout=10)
        response.raise_for_status()
        return [child["data"] for child in response.json()["data"]["children"]]
    except Exception:
        return []

def _compute_volume_estimate(total_results: int) -> str:
    if total_results < 5:
        return "low"
    elif total_results < 15:
        return "moderate"
    elif total_results < 30:
        return "high"
    return "viral"

def _build_trend_analysis(
    topic: str,
    reddit_posts: List[Dict],
    twitter_results: List[Dict],
    linkedin_results: List[Dict],
) -> TrendAnalysis:
    """Build TrendAnalysis directly from raw fetched data — no LLM call needed."""
    platforms_searched: List[str] = []
    platform_summaries: Dict[str, str] = {}
    top_posts: List[TrendPost] = []
    all_hashtags: set = set()
    total_results = 0

    if reddit_posts:
        platforms_searched.append("Reddit")
        total_results += len(reddit_posts)
        top_titles = [p.get("title", "") for p in reddit_posts[:3] if p.get("title")]
        platform_summaries["Reddit"] = (
            f"Found {len(reddit_posts)} hot posts. "
            f"Top discussions: {'; '.join(top_titles)}."
        )
        for post in reddit_posts[:10]:
            permalink = post.get("permalink", "")
            url = f"https://www.reddit.com{permalink}" if permalink else post.get("url", "")
            top_posts.append(TrendPost(
                platform="Reddit",
                title=post.get("title", "No title"),
                url=url,
                score=post.get("score"),
                subreddit=post.get("subreddit"),
                num_comments=post.get("num_comments"),
            ))
            all_hashtags.update(re.findall(r'#\w+', post.get("title", "")))

    if twitter_results:
        platforms_searched.append("Twitter/X")
        total_results += len(twitter_results)
        top_titles = [r["title"] for r in twitter_results[:3] if r.get("title")]
        platform_summaries["Twitter/X"] = (
            f"Found {len(twitter_results)} public results. "
            f"Topics: {'; '.join(top_titles)}."
        )
        for r in twitter_results[:8]:
            top_posts.append(TrendPost(platform="Twitter/X", title=r["title"], url=r["href"]))
            all_hashtags.update(re.findall(r'#\w+', r["title"] + " " + r.get("body", "")))

    if linkedin_results:
        platforms_searched.append("LinkedIn")
        total_results += len(linkedin_results)
        top_titles = [r["title"] for r in linkedin_results[:3] if r.get("title")]
        platform_summaries["LinkedIn"] = (
            f"Found {len(linkedin_results)} publicly indexed results (paywall limits coverage). "
            f"Topics: {'; '.join(top_titles)}."
        )
        for r in linkedin_results[:6]:
            top_posts.append(TrendPost(platform="LinkedIn", title=r["title"], url=r["href"]))
            all_hashtags.update(re.findall(r'#\w+', r["title"] + " " + r.get("body", "")))

    volume = _compute_volume_estimate(total_results)
    platform_str = ", ".join(platforms_searched) or "no platforms"
    narrative_parts = [
        f"Scanned {total_results} total results across {platform_str} (volume: {volume})."
    ]
    if reddit_posts:
        top = reddit_posts[0]
        narrative_parts.append(
            f"Top Reddit post: \"{top.get('title', '')}\" "
            f"(score {top.get('score', 0)}, {top.get('num_comments', 0)} comments)."
        )
    if twitter_results:
        narrative_parts.append(f"Twitter/X shows {len(twitter_results)} relevant public results.")
    if linkedin_results:
        narrative_parts.append(
            f"LinkedIn has {len(linkedin_results)} publicly indexed results "
            f"(full content may require login)."
        )

    return TrendAnalysis(
        topic=topic,
        platforms_searched=platforms_searched,
        top_posts=top_posts,
        top_hashtags=sorted(all_hashtags)[:10],
        platform_summaries=platform_summaries,
        overall_trend_narrative=" ".join(narrative_parts),
        volume_estimate=volume,
        fetched_at=datetime.now().isoformat(),
    )

# === AGENT TOOL FUNCTIONS (plain functions — registered via agent.tool() below) ===

def research_documents(ctx: RunContext[ResearchDeps], query: str) -> str:
    """Query ChromaDB for relevant document chunks using semantic search"""
    if 'chroma_collection' not in st.session_state:
        return "Document database not initialized."

    collection = st.session_state.chroma_collection
    try:
        results = collection.query(query_texts=[query], n_results=3)
        if not results or not results['documents'] or len(results['documents'][0]) == 0:
            return f"No relevant information found in documents for: '{query}'"

        response = "**Based on document analysis:**\n\n"
        for doc, metadata in zip(results['documents'][0], results['metadatas'][0]):
            source = metadata.get('source', 'Unknown source')
            response += f"**[Source: {source}]**\n{doc}\n\n"
        return response
    except Exception as e:
        return f"Error searching documents: {str(e)}"

def research_web(ctx: RunContext[ResearchDeps], query: str) -> str:
    """Search the web for information"""
    results = search_web(query, num_results=5)
    output = []
    for i, result in enumerate(results, 1):
        output.append(f"\n[{i}] {result['title']}")
        output.append(f"    {result['body']}")
        output.append(f"    Source: {result['href']}")
    return "\n".join(output) if output else "No web results found"

def analyze_image(ctx: RunContext[ResearchDeps], image_path: str, analysis_prompt: str) -> str:
    """Analyze an image and extract information"""
    if not os.path.exists(image_path):
        return f"Image file not found: {image_path}"
    try:
        img = Image.open(image_path)
        info = f"Image: {Path(image_path).name}, Size: {img.size}, Mode: {img.mode}"
        return f"Image analyzed: {info}. Prompt: {analysis_prompt}"
    except Exception as e:
        return f"Error analyzing image: {str(e)}"

def get_loaded_documents_summary(ctx: RunContext[ResearchDeps]) -> str:
    """Get a summary of loaded documents"""
    if 'loaded_doc_names' not in st.session_state or not st.session_state.loaded_doc_names:
        return "No documents currently loaded."
    summary = f"Loaded {len(st.session_state.loaded_doc_names)} documents:\n"
    for doc_name in sorted(st.session_state.loaded_doc_names):
        summary += f"  - {doc_name}\n"
    return summary

def fetch_reddit_trends(ctx: RunContext[ResearchDeps], topic: str, subreddit: str = "all") -> str:
    """
    Fetch trending posts from Reddit using the public JSON API.

    Args:
        topic: Topic or keyword to search. Empty string fetches general hot posts.
        subreddit: Subreddit to search (default 'all'). E.g. 'MachineLearning', 'technology'.

    Returns:
        Formatted list of trending Reddit posts with titles, scores, comment counts, URLs.
    """
    posts = _fetch_reddit_posts(topic, subreddit, limit=15)
    if not posts:
        return f"Reddit unavailable or no results for '{topic}' in r/{subreddit}."

    hashtags = []
    lines = [f"Reddit Trends — r/{subreddit} — '{topic}'\n"]
    for i, post in enumerate(posts, 1):
        title = post.get("title", "No title")
        score = post.get("score", 0)
        comments = post.get("num_comments", 0)
        permalink = post.get("permalink", "")
        url = f"https://www.reddit.com{permalink}" if permalink else post.get("url", "")
        sub = post.get("subreddit", subreddit)
        lines.append(f"[{i}] {title}")
        lines.append(f"     Score: {score} | Comments: {comments} | r/{sub}")
        lines.append(f"     URL: {url}")
        hashtags.extend(re.findall(r'#\w+', title))

    if hashtags:
        lines.append(f"\nHashtags found: {', '.join(set(hashtags))}")
    lines.append(f"\nVolume estimate: {_compute_volume_estimate(len(posts))} ({len(posts)} posts)")
    lines.append(f"Fetched at: {datetime.now().isoformat()}")
    return "\n".join(lines)

def fetch_twitter_trends(ctx: RunContext[ResearchDeps], topic: str) -> str:
    """
    Search for trending Twitter/X content via DuckDuckGo site-scoped search.

    Args:
        topic: Hashtag or topic to search for on Twitter/X.

    Returns:
        Formatted list of Twitter/X search results with titles, snippets, URLs.
    """
    results_site = search_web(f"site:twitter.com OR site:x.com {topic}", num_results=8)
    results_hashtag = search_web(f"#{topic} trending twitter", num_results=5)

    seen_urls: set = set()
    combined = []
    for r in results_site + results_hashtag:
        if r['href'] not in seen_urls:
            seen_urls.add(r['href'])
            combined.append(r)

    if not combined:
        return f"No Twitter/X results found for '{topic}'."

    hashtags = []
    lines = [f"Twitter/X Trends — '{topic}'\n"]
    for i, result in enumerate(combined, 1):
        lines.append(f"[Twitter] [{i}] {result['title']}")
        lines.append(f"     {result['body']}")
        lines.append(f"     URL: {result['href']}")
        hashtags.extend(re.findall(r'#\w+', result['title'] + ' ' + result['body']))

    if hashtags:
        lines.append(f"\nHashtags found: {', '.join(set(hashtags))}")
    lines.append(f"\nVolume estimate: {_compute_volume_estimate(len(combined))} ({len(combined)} results)")
    lines.append(f"Fetched at: {datetime.now().isoformat()}")
    return "\n".join(lines)

def fetch_linkedin_trends(ctx: RunContext[ResearchDeps], topic: str) -> str:
    """
    Search for trending LinkedIn professional content via DuckDuckGo site-scoped search.

    Args:
        topic: Topic or keyword to search for on LinkedIn.

    Returns:
        Formatted LinkedIn results. Note: limited to publicly indexed content only.
    """
    results_site = search_web(f"site:linkedin.com {topic} trending", num_results=8)
    results_general = search_web(f"linkedin professionals {topic} discussion", num_results=4)

    seen_urls: set = set()
    combined = []
    for r in results_site + results_general:
        if r['href'] not in seen_urls:
            seen_urls.add(r['href'])
            combined.append(r)

    if not combined:
        return f"No LinkedIn results for '{topic}' (heavy paywall — public index limited)."

    hashtags = []
    lines = [f"LinkedIn Trends — '{topic}'\n"]
    lines.append("Note: sourced via DuckDuckGo public index — paywalled content may be missing.\n")
    for i, result in enumerate(combined, 1):
        lines.append(f"[LinkedIn] [{i}] {result['title']}")
        lines.append(f"     {result['body']}")
        lines.append(f"     URL: {result['href']}")
        hashtags.extend(re.findall(r'#\w+', result['title'] + ' ' + result['body']))

    if hashtags:
        lines.append(f"\nHashtags found: {', '.join(set(hashtags))}")
    lines.append(f"\nVolume estimate: {_compute_volume_estimate(len(combined))} ({len(combined)} results)")
    lines.append(f"Fetched at: {datetime.now().isoformat()}")
    return "\n".join(lines)

def compare_trends_across_platforms(
    ctx: RunContext[ResearchDeps],
    topic: str,
    platforms: str = "reddit,twitter,linkedin"
) -> str:
    """
    Compare trend presence of a topic across multiple social media platforms.

    Args:
        topic: Topic or hashtag to compare.
        platforms: Comma-separated platforms. Valid: reddit, twitter, linkedin.

    Returns:
        Side-by-side platform comparison with overall volume estimate.
    """
    platform_list = [p.strip().lower() for p in platforms.split(",") if p.strip()]
    sections = []
    total_results = 0

    for platform in platform_list:
        if platform == "reddit":
            posts = _fetch_reddit_posts(topic, "all", limit=10)
            lines = ["--- Platform: Reddit (r/all) ---"]
            if posts:
                for i, post in enumerate(posts[:10], 1):
                    title = post.get("title", "No title")
                    score = post.get("score", 0)
                    permalink = post.get("permalink", "")
                    url = f"https://www.reddit.com{permalink}" if permalink else ""
                    lines.append(f"  [{i}] {title} (score: {score})")
                    if url:
                        lines.append(f"       {url}")
                total_results += len(posts)
            else:
                lines.append("  Reddit unavailable or no results.")
            sections.append("\n".join(lines))

        elif platform == "twitter":
            results = search_web(f"site:twitter.com OR site:x.com {topic}", num_results=8)
            lines = ["--- Platform: Twitter/X ---"]
            seen: set = set()
            deduped = [r for r in results if not (r['href'] in seen or seen.add(r['href']))]
            if deduped:
                for i, r in enumerate(deduped[:8], 1):
                    lines.append(f"  [{i}] {r['title']}")
                    lines.append(f"       {r['href']}")
                total_results += len(deduped)
            else:
                lines.append("  No Twitter/X results found.")
            sections.append("\n".join(lines))

        elif platform == "linkedin":
            results = search_web(f"site:linkedin.com {topic}", num_results=6)
            lines = ["--- Platform: LinkedIn ---", "  (Public index only)"]
            seen = set()
            deduped = [r for r in results if not (r['href'] in seen or seen.add(r['href']))]
            if deduped:
                for i, r in enumerate(deduped[:6], 1):
                    lines.append(f"  [{i}] {r['title']}")
                    lines.append(f"       {r['href']}")
                total_results += len(deduped)
            else:
                lines.append("  No LinkedIn results found.")
            sections.append("\n".join(lines))

    volume = _compute_volume_estimate(total_results)
    header = [
        f"Cross-Platform Comparison — '{topic}'",
        f"Platforms: {', '.join(platform_list)}",
        f"Overall volume: {volume} ({total_results} total results)",
        f"Fetched at: {datetime.now().isoformat()}",
        ""
    ]
    return "\n".join(header) + "\n\n".join(sections)

# === INITIALIZE SESSION STATE ===

# ChromaDB
if 'chroma_client' not in st.session_state:
    persistent_dir = os.path.join(os.path.expanduser("~"), ".chroma_research")
    os.makedirs(persistent_dir, exist_ok=True)
    st.session_state.chroma_client = chromadb.PersistentClient(path=persistent_dir)
    try:
        st.session_state.chroma_collection = st.session_state.chroma_client.get_or_create_collection(
            name="research_documents",
            metadata={"hnsw:space": "cosine"}
        )
    except Exception as e:
        st.error(f"Error initializing ChromaDB: {e}")

# Shared model config
if 'model_config' not in st.session_state:
    st.session_state.model_config = {
        "api_base": "http://localhost:11434/v1",
        "model_name": "qwen3.5:latest"
    }

def _make_model():
    cfg = st.session_state.model_config
    return OpenAIChatModel(
        model_name=cfg["model_name"],
        provider=OpenAIProvider(base_url=cfg["api_base"])
    )

# Research Agent
if 'research_agent' not in st.session_state:
    _ra = Agent(
        model=_make_model(),
        deps_type=ResearchDeps,
        output_type=ResearchResult,
        system_prompt=RESEARCH_SYSTEM_PROMPT
    )
    _ra.tool(research_documents)
    _ra.tool(research_web)
    _ra.tool(analyze_image)
    _ra.tool(get_loaded_documents_summary)
    st.session_state.research_agent = _ra

# Trend Agent
if 'trend_agent' not in st.session_state:
    _ta = Agent(
        model=_make_model(),
        deps_type=ResearchDeps,
        output_type=TrendAnalysis,
        system_prompt=TREND_SYSTEM_PROMPT
    )
    _ta.tool(fetch_reddit_trends)
    _ta.tool(fetch_twitter_trends)
    _ta.tool(fetch_linkedin_trends)
    _ta.tool(compare_trends_across_platforms)
    st.session_state.trend_agent = _ta

# Synthesis Agent
if 'synthesis_agent' not in st.session_state:
    _sa = Agent(
        model=_make_model(),
        output_type=BriefResponse,
        system_prompt=SYNTHESIS_SYSTEM_PROMPT,
        retries=3,
    )
    st.session_state.synthesis_agent = _sa

# Other session state
if 'deps' not in st.session_state:
    st.session_state.deps = ResearchDeps()

if 'loaded_doc_names' not in st.session_state:
    st.session_state.loaded_doc_names = set()

if 'pipeline_history' not in st.session_state:
    st.session_state.pipeline_history = []

# === SIDEBAR ===

with st.sidebar:
    st.title("📚 Document Manager")

    uploaded_files = st.file_uploader(
        "Upload documents (PDF, TXT, MD)",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True
    )

    if uploaded_files:
        for uploaded_file in uploaded_files:
            if uploaded_file.name not in st.session_state.loaded_doc_names:
                try:
                    if uploaded_file.type == "application/pdf":
                        content = extract_pdf_from_bytes(uploaded_file.getbuffer())
                    else:
                        content = uploaded_file.getvalue().decode("utf-8")

                    num_chunks = add_document_to_chroma(
                        st.session_state.chroma_collection,
                        uploaded_file.name,
                        content
                    )
                    st.session_state.loaded_doc_names.add(uploaded_file.name)
                    st.session_state.deps.loaded_documents[uploaded_file.name] = content
                    st.success(f"Loaded: {uploaded_file.name} ({num_chunks} chunks)")
                except Exception as e:
                    st.error(f"Error loading {uploaded_file.name}: {str(e)}")

    st.divider()

    st.subheader("📋 Loaded Documents")
    if st.session_state.loaded_doc_names:
        for doc_name in sorted(st.session_state.loaded_doc_names):
            if doc_name in st.session_state.deps.loaded_documents:
                word_count = len(st.session_state.deps.loaded_documents[doc_name].split())
                st.write(f"📄 **{doc_name}** ({word_count} words)")

        if st.button("Clear All Documents"):
            st.session_state.loaded_doc_names.clear()
            st.session_state.deps.loaded_documents.clear()
            try:
                st.session_state.chroma_client.delete_collection(name="research_documents")
                st.session_state.chroma_collection = st.session_state.chroma_client.get_or_create_collection(
                    name="research_documents",
                    metadata={"hnsw:space": "cosine"}
                )
            except Exception as e:
                st.warning(f"Note: {e}")
            st.rerun()
    else:
        st.info("No documents loaded yet.")

    st.divider()

    st.subheader("⚙️ Settings")
    api_base = st.text_input("Ollama API Base URL", value="http://localhost:11434/v1")
    model_name = st.text_input("Model Name", value="qwen3.5:latest")
    st.session_state.model_config = {"api_base": api_base, "model_name": model_name}

    st.divider()

    st.subheader("📊 Statistics")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Documents", len(st.session_state.loaded_doc_names))
    with col2:
        st.metric("Pipeline Runs", len(st.session_state.pipeline_history))

    total_words = sum(len(c.split()) for c in st.session_state.deps.loaded_documents.values())
    st.metric("Total Words Indexed", total_words)

# === MAIN CHAT AREA ===

st.title("📊 Research Intelligence Brief")
st.write(
    "Enter any topic. The pipeline runs automatically: "
    "**Research** → **Social Media Trends** → **Synthesized Brief**."
)

# Replay pipeline history
for entry in st.session_state.pipeline_history:
    with st.chat_message("user", avatar="👤"):
        st.markdown(f"**{entry['topic']}**")

    with st.chat_message("assistant", avatar="🤖"):
        brief: BriefResponse = entry['brief']
        st.markdown(brief.brief)

        col_a, col_b = st.columns(2)
        with col_a:
            if brief.key_takeaways:
                st.subheader("Key Takeaways")
                for t in brief.key_takeaways:
                    st.write(f"• {t}")
        with col_b:
            if brief.recommended_next_steps:
                st.subheader("Next Steps")
                for step in brief.recommended_next_steps:
                    st.write(f"• {step}")

        research_result: ResearchResult = entry['research_result']
        trend_analysis: TrendAnalysis = entry['trend_analysis']

        with st.expander("Research Details"):
            st.markdown(research_result.summary)
            if brief.research_highlights:
                st.subheader("Highlights")
                for h in brief.research_highlights:
                    st.write(f"• {h}")
            if research_result.sources:
                st.subheader("Sources")
                for s in research_result.sources:
                    st.markdown(f"- {s}")

        with st.expander("Trend Details"):
            st.markdown(trend_analysis.overall_trend_narrative)
            if brief.trend_highlights:
                st.subheader("Highlights")
                for h in brief.trend_highlights:
                    st.write(f"• {h}")
            if trend_analysis.platform_summaries:
                st.subheader("By Platform")
                for platform, summary in trend_analysis.platform_summaries.items():
                    st.markdown(f"**{platform}:** {summary}")
            if trend_analysis.top_hashtags:
                st.write(f"**Top hashtags:** {', '.join(trend_analysis.top_hashtags)}")
            st.caption(f"Volume: {trend_analysis.volume_estimate} | Fetched: {trend_analysis.fetched_at[:16]}")

# Input bar
col_input, col_clear = st.columns([0.9, 0.1])

with col_input:
    user_input = st.chat_input("Enter a research topic or question...")

with col_clear:
    if st.button("🗑️", help="Clear history", key="clear_pipeline"):
        st.session_state.pipeline_history.clear()
        st.rerun()

# Pipeline execution
if user_input:
    topic = user_input.strip()

    with st.chat_message("user", avatar="👤"):
        st.markdown(f"**{topic}**")

    with st.chat_message("assistant", avatar="🤖"):
        research_result = None
        trend_analysis = None
        brief = None

        try:
            with st.status("Step 1/3 — Researching documents and web...", expanded=True) as step1:
                print(f"[Pipeline] Step 1: researching '{topic}'")
                st.write("Calling research agent…")
                research_result = st.session_state.research_agent.run_sync(
                    f"Research the following topic thoroughly: {topic}",
                    deps=st.session_state.deps
                ).output
                print(f"[Pipeline] Step 1 done — source: {research_result.source_type}, sources: {len(research_result.sources)}")
                st.write(f"Done — source type: **{research_result.source_type}** | sources found: **{len(research_result.sources)}**")
                step1.update(label="Step 1/3 — Research complete ✓", state="complete")

            with st.status("Step 2/3 — Fetching social media trends...", expanded=True) as step2:
                print(f"[Pipeline] Step 2: fetching trends for '{topic}'")

                st.write("Fetching Reddit posts…")
                print(f"[Trends] Reddit → r/all for '{topic}'")
                reddit_posts = _fetch_reddit_posts(topic, "all", limit=10)
                print(f"[Trends] Reddit → {len(reddit_posts)} posts")
                st.write(f"Reddit: **{len(reddit_posts)} posts** retrieved")

                st.write("Searching Twitter/X…")
                print(f"[Trends] Twitter/X → searching '{topic}'")
                twitter_results = search_web(f"site:twitter.com OR site:x.com {topic}", num_results=5)
                print(f"[Trends] Twitter/X → {len(twitter_results)} results")
                st.write(f"Twitter/X: **{len(twitter_results)} results** found")

                st.write("Searching LinkedIn…")
                print(f"[Trends] LinkedIn → searching '{topic}'")
                linkedin_results = search_web(f"site:linkedin.com {topic}", num_results=5)
                print(f"[Trends] LinkedIn → {len(linkedin_results)} results")
                st.write(f"LinkedIn: **{len(linkedin_results)} results** found (public index)")

                trend_analysis = _build_trend_analysis(topic, reddit_posts, twitter_results, linkedin_results)
                print(f"[Trends] volume={trend_analysis.volume_estimate}, platforms={trend_analysis.platforms_searched}, hashtags={trend_analysis.top_hashtags[:5]}")
                st.write(
                    f"Volume: **{trend_analysis.volume_estimate}** | "
                    f"Hashtags: {', '.join(trend_analysis.top_hashtags[:5]) or 'none detected'}"
                )
                step2.update(label="Step 2/3 — Trends collected ✓", state="complete")

            with st.status("Step 3/3 — Synthesizing brief...", expanded=True) as step3:
                print(f"[Pipeline] Step 3: synthesizing brief for '{topic}'")
                st.write("Building synthesis prompt…")
                synthesis_prompt = SYNTHESIS_PROMPT_TEMPLATE.format(
                    topic=topic,
                    research_source_type=research_result.source_type,
                    research_summary=research_result.summary,
                    research_sources_formatted="\n".join(
                        f"- {s}" for s in research_result.sources
                    ) or "None listed",
                    trend_platforms=", ".join(trend_analysis.platforms_searched),
                    trend_volume=trend_analysis.volume_estimate,
                    trend_fetched_at=trend_analysis.fetched_at,
                    trend_overall_narrative=trend_analysis.overall_trend_narrative,
                    trend_platform_summaries_formatted="\n".join(
                        f"[{p}]: {s}" for p, s in trend_analysis.platform_summaries.items()
                    ) or "No per-platform summaries available.",
                    trend_hashtags=", ".join(trend_analysis.top_hashtags) or "none found",
                    generated_at=datetime.now().isoformat(),
                )
                st.write("Calling synthesis agent…")
                brief = st.session_state.synthesis_agent.run_sync(synthesis_prompt).output
                print(f"[Pipeline] Step 3 done — {len(brief.brief)} chars, {len(brief.key_takeaways)} takeaways")
                st.write(f"Done — **{len(brief.brief)} characters** | **{len(brief.key_takeaways)} takeaways**")
                step3.update(label="Step 3/3 — Brief ready ✓", state="complete")

            # Display brief
            st.markdown(brief.brief)
            st.divider()

            col_a, col_b = st.columns(2)
            with col_a:
                if brief.key_takeaways:
                    st.subheader("Key Takeaways")
                    for t in brief.key_takeaways:
                        st.write(f"• {t}")
            with col_b:
                if brief.recommended_next_steps:
                    st.subheader("Recommended Next Steps")
                    for step in brief.recommended_next_steps:
                        st.write(f"• {step}")

            with st.expander("Research Details"):
                st.markdown(research_result.summary)
                if brief.research_highlights:
                    st.subheader("Highlights")
                    for h in brief.research_highlights:
                        st.write(f"• {h}")
                if research_result.sources:
                    st.subheader("Sources")
                    for s in research_result.sources:
                        st.markdown(f"- {s}")

            with st.expander("Trend Details"):
                st.markdown(trend_analysis.overall_trend_narrative)
                if brief.trend_highlights:
                    st.subheader("Highlights")
                    for h in brief.trend_highlights:
                        st.write(f"• {h}")
                if trend_analysis.platform_summaries:
                    st.subheader("By Platform")
                    for platform, summary in trend_analysis.platform_summaries.items():
                        st.markdown(f"**{platform}:** {summary}")
                if trend_analysis.top_hashtags:
                    st.write(f"**Top hashtags:** {', '.join(trend_analysis.top_hashtags)}")
                st.caption(
                    f"Volume: {trend_analysis.volume_estimate} | "
                    f"Fetched: {trend_analysis.fetched_at[:16]}"
                )

            # Persist to history
            st.session_state.pipeline_history.append({
                "topic": topic,
                "brief": brief,
                "research_result": research_result,
                "trend_analysis": trend_analysis,
                "timestamp": datetime.now().isoformat(),
            })
            st.session_state.deps.research_history.append({
                "timestamp": brief.generated_at,
                "query": topic,
                "summary": brief.brief,
                "source_type": research_result.source_type,
            })

        except Exception as e:
            tb = traceback.format_exc()
            print(f"[Pipeline] ERROR: {tb}")
            st.error(f"Pipeline error: {str(e)}")
            with st.expander("Full error details (for debugging)"):
                st.code(tb, language="python")

# Footer
st.divider()
st.caption("📊 Research Intelligence Brief v2.0 | Research Agent + Trend Agent + Synthesis")
