import os
import sys
import re
import time
import base64
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from datetime import datetime
from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
import PyPDF2
import requests
from PIL import Image
from io import BytesIO

# === MODEL BACKEND ===

ollama_model = OpenAIChatModel(
    model_name='qwen3.5:latest',
    provider=OpenAIProvider(base_url='http://localhost:11434/v1'),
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
- top_hashtags: Extract from post titles and snippets. Include inferred hashtags if explicit ones
  are scarce.
- volume_estimate: 'low' (<5 results), 'moderate' (5-14), 'high' (15-29), 'viral' (30+).
- fetched_at: Current ISO 8601 timestamp.
"""

SYNTHESIS_SYSTEM_PROMPT = """
You are an executive research synthesizer. You receive structured research findings AND social
media trend findings for the same topic, and must produce a single coherent brief.

Instructions:
- brief: 3-5 paragraphs. Open with the core research finding. Follow with what social media is
  saying. Close with strategic implications. Paraphrase — do not paste raw URLs or post titles verbatim.
- key_takeaways: Exactly 3-5 standalone, actionable bullets.
- research_highlights: 2-3 specific facts, statistics, or quotes from the research input.
- trend_highlights: 2-3 specific observations (platform, volume, sentiment) from the trends input.
- recommended_next_steps: 2-4 concrete actions ordered from most to least time-sensitive.
- generated_at: Current ISO 8601 timestamp.
- Do not invent information not present in the inputs. Flag gaps explicitly.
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

def load_documents(folder_path: str) -> Dict[str, str]:
    documents = {}
    if not os.path.exists(folder_path):
        print(f"Folder {folder_path} not found")
        return documents
    for filename in os.listdir(folder_path):
        filepath = os.path.join(folder_path, filename)
        if filename.lower().endswith(".pdf"):
            documents[filename] = extract_pdf_text(filepath)
        elif filename.lower().endswith((".md", ".txt")):
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    documents[filename] = f.read()
            except Exception as e:
                documents[filename] = f"Error reading file: {str(e)}"
    return documents

def encode_image_to_base64(image_path: str) -> str:
    try:
        with open(image_path, 'rb') as img_file:
            return base64.b64encode(img_file.read()).decode('utf-8')
    except Exception as e:
        return f"Error encoding image: {str(e)}"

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

# === THREE AGENTS ===

research_agent = Agent(
    model=ollama_model,
    deps_type=ResearchDeps,
    output_type=ResearchResult,
    system_prompt=RESEARCH_SYSTEM_PROMPT
)

trend_agent = Agent(
    model=ollama_model,
    deps_type=ResearchDeps,
    output_type=TrendAnalysis,
    system_prompt=TREND_SYSTEM_PROMPT
)

synthesis_agent = Agent(
    model=ollama_model,
    output_type=BriefResponse,
    system_prompt=SYNTHESIS_SYSTEM_PROMPT,
    retries=3,
)

# === RESEARCH AGENT TOOLS ===

@research_agent.tool
def research_documents(ctx: RunContext[ResearchDeps], query: str) -> str:
    """Search through loaded documents for information matching the query"""
    documents = ctx.deps.loaded_documents
    if not documents:
        return "No documents loaded."

    results = []
    query_lower = query.lower()
    for doc_name, content in documents.items():
        lines = content.split('\n')
        relevant_lines = [line for line in lines if query_lower in line.lower()]
        if relevant_lines:
            results.append(f"\n--- From {doc_name} ---")
            results.extend(relevant_lines[:10])

    return "\n".join(results) if results else f"No relevant information found in documents for: {query}"

@research_agent.tool
def research_web(ctx: RunContext[ResearchDeps], query: str) -> str:
    """Search the web for information"""
    results = search_web(query, num_results=5)
    output = []
    for i, result in enumerate(results, 1):
        output.append(f"\n[{i}] {result['title']}")
        output.append(f"    {result['body']}")
        output.append(f"    Source: {result['href']}")
    return "\n".join(output) if output else "No web results found"

@research_agent.tool
def analyze_image(ctx: RunContext[ResearchDeps], image_path: str, analysis_prompt: str) -> str:
    """Analyze an image and extract information based on the provided prompt"""
    if not os.path.exists(image_path):
        return f"Image file not found: {image_path}"
    try:
        img = Image.open(image_path)
        info = f"Image: {Path(image_path).name}, Size: {img.size}, Mode: {img.mode}"
        return f"Image loaded: {info}. Analysis prompt: {analysis_prompt}"
    except Exception as e:
        return f"Error analyzing image: {str(e)}"

@research_agent.tool
def get_loaded_documents_summary(ctx: RunContext[ResearchDeps]) -> str:
    """Get a summary of all loaded documents"""
    documents = ctx.deps.loaded_documents
    if not documents:
        return "No documents currently loaded."
    summary = f"Loaded {len(documents)} documents:\n"
    for name, content in documents.items():
        summary += f"  - {name} ({len(content.split())} words)\n"
    return summary

# === TREND AGENT TOOLS ===

@trend_agent.tool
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
    volume = _compute_volume_estimate(len(posts))
    lines.append(f"\nVolume estimate: {volume} ({len(posts)} posts)")
    lines.append(f"Fetched at: {datetime.now().isoformat()}")
    return "\n".join(lines)

@trend_agent.tool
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
    volume = _compute_volume_estimate(len(combined))
    lines.append(f"\nVolume estimate: {volume} ({len(combined)} results)")
    lines.append(f"Fetched at: {datetime.now().isoformat()}")
    return "\n".join(lines)

@trend_agent.tool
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
    volume = _compute_volume_estimate(len(combined))
    lines.append(f"\nVolume estimate: {volume} ({len(combined)} results)")
    lines.append(f"Fetched at: {datetime.now().isoformat()}")
    return "\n".join(lines)

@trend_agent.tool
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

# === PIPELINE ORCHESTRATOR ===

def run_research_pipeline(
    topic: str,
    deps: ResearchDeps
) -> Tuple[ResearchResult, TrendAnalysis, BriefResponse]:
    """
    Run the three-agent research pipeline and return all three outputs.

    Steps:
      1. research_agent  — gathers facts from documents and web
      2. trend_agent     — gathers social media trends
      3. synthesis_agent — merges both into a single brief
    """
    # Step 1: Research
    research_result: ResearchResult = research_agent.run_sync(
        f"Research the following topic thoroughly: {topic}",
        deps=deps
    ).output

    # Step 2: Trends
    trend_analysis: TrendAnalysis = trend_agent.run_sync(
        f"Find and analyze social media trends for the topic: {topic}",
        deps=deps
    ).output

    # Step 3: Synthesize
    synthesis_prompt = SYNTHESIS_PROMPT_TEMPLATE.format(
        topic=topic,
        research_source_type=research_result.source_type,
        research_summary=research_result.summary,
        research_sources_formatted="\n".join(f"- {s}" for s in research_result.sources) or "None listed",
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
    brief: BriefResponse = synthesis_agent.run_sync(synthesis_prompt).output

    # Update history
    deps.research_history.append({
        "timestamp": brief.generated_at,
        "query": topic,
        "summary": brief.brief,
        "source_type": research_result.source_type,
    })

    return research_result, trend_analysis, brief

# === CLI ===

def interactive_chat():
    """Run the research + trend pipeline in interactive CLI mode"""
    deps = ResearchDeps()

    print("=" * 60)
    print("RESEARCH + TREND INTELLIGENCE PIPELINE")
    print("=" * 60)
    print("\nEvery query runs 3 steps: Research → Trends → Brief\n")
    print("Commands:")
    print("  load <folder_path>    - Load documents from a folder")
    print("  docs                  - Show loaded documents")
    print("  history               - Show last 5 pipeline runs")
    print("  exit / quit           - Exit")
    print("\nTopic prefixes (full pipeline runs either way):")
    print("  trends <topic>        - Emphasize cross-platform trends")
    print("  reddit <topic>        - Emphasize Reddit discussion")
    print("  twitter <topic>       - Emphasize Twitter/X discussion")
    print("  linkedin <topic>      - Emphasize LinkedIn discussion")
    print("  compare <topic>       - Emphasize platform comparison")
    print("=" * 60 + "\n")

    while True:
        user_input = input("You: ").strip()

        if not user_input:
            continue

        if user_input.lower() in ['exit', 'quit']:
            print("Goodbye!")
            break

        # --- Non-pipeline commands ---
        if user_input.lower().startswith('load '):
            folder_path = user_input[5:].strip()
            print(f"\nLoading documents from: {folder_path}")
            docs = load_documents(folder_path)
            deps.loaded_documents.update(docs)
            print(f"Loaded {len(docs)} documents!\n")
            continue

        if user_input.lower() == 'docs':
            if not deps.loaded_documents:
                print("\nNo documents currently loaded.\n")
            else:
                print(f"\nLoaded {len(deps.loaded_documents)} documents:")
                for name, content in deps.loaded_documents.items():
                    print(f"  - {name} ({len(content.split())} words)")
                print()
            continue

        if user_input.lower() == 'history':
            if not deps.research_history:
                print("\nNo pipeline history yet.\n")
            else:
                print("\nRecent pipeline runs:")
                for i, entry in enumerate(deps.research_history[-5:], 1):
                    q = entry['query'][:60]
                    ts = entry.get('timestamp', '')[:16]
                    print(f"  {i}. [{ts}] {q}")
                print()
            continue

        # --- Topic normalization ---
        topic = user_input

        if user_input.lower().startswith('trends '):
            topic = user_input[7:].strip()
        elif user_input.lower().startswith('reddit '):
            parts = user_input[7:].strip().split()
            subreddit_override = next((p[2:] for p in parts if p.startswith('r/')), None)
            topic = " ".join(p for p in parts if not p.startswith('r/'))
        elif user_input.lower().startswith('twitter '):
            topic = user_input[8:].strip()
        elif user_input.lower().startswith('linkedin '):
            topic = user_input[9:].strip()
        elif user_input.lower().startswith('compare '):
            topic = user_input[8:].strip()

        if not topic:
            print("Please provide a topic.\n")
            continue

        # --- Pipeline ---
        try:
            print(f"\n[1/3] Researching '{topic}'...")
            print("      → Calling research agent (documents + web)...")
            research_result: ResearchResult = research_agent.run_sync(
                f"Research the following topic thoroughly: {topic}",
                deps=deps
            ).output
            print(f"      ✓ Done — source: {research_result.source_type} | sources: {len(research_result.sources)}")

            print(f"\n[2/3] Fetching social media trends for '{topic}'...")
            print("      → Reddit r/all...")
            reddit_posts = _fetch_reddit_posts(topic, "all", limit=10)
            print(f"      ✓ Reddit: {len(reddit_posts)} posts")

            print("      → Twitter/X...")
            twitter_results = search_web(f"site:twitter.com OR site:x.com {topic}", num_results=5)
            print(f"      ✓ Twitter/X: {len(twitter_results)} results")

            print("      → LinkedIn...")
            linkedin_results = search_web(f"site:linkedin.com {topic}", num_results=5)
            print(f"      ✓ LinkedIn: {len(linkedin_results)} results")

            trend_analysis: TrendAnalysis = _build_trend_analysis(topic, reddit_posts, twitter_results, linkedin_results)
            print(f"      ✓ Volume: {trend_analysis.volume_estimate} | Platforms: {', '.join(trend_analysis.platforms_searched)}")
            if trend_analysis.top_hashtags:
                print(f"        Hashtags: {', '.join(trend_analysis.top_hashtags[:5])}")

            print(f"\n[3/3] Synthesizing brief...")
            print("      → Calling synthesis agent...")
            synthesis_prompt = SYNTHESIS_PROMPT_TEMPLATE.format(
                topic=topic,
                research_source_type=research_result.source_type,
                research_summary=research_result.summary,
                research_sources_formatted="\n".join(f"- {s}" for s in research_result.sources) or "None listed",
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
            brief: BriefResponse = synthesis_agent.run_sync(synthesis_prompt).output
            print(f"      ✓ Done — {len(brief.brief)} chars | {len(brief.key_takeaways)} takeaways\n")

            # --- Output ---
            print("=" * 60)
            print(f"BRIEF: {topic.upper()}")
            print("=" * 60)
            print(brief.brief)
            print()

            if brief.key_takeaways:
                print("KEY TAKEAWAYS:")
                for t in brief.key_takeaways:
                    print(f"  • {t}")
                print()

            if brief.research_highlights:
                print("RESEARCH HIGHLIGHTS:")
                for h in brief.research_highlights:
                    print(f"  • {h}")
                print()

            if brief.trend_highlights:
                print("TREND HIGHLIGHTS:")
                for h in brief.trend_highlights:
                    print(f"  • {h}")
                print()

            if brief.recommended_next_steps:
                print("RECOMMENDED NEXT STEPS:")
                for step in brief.recommended_next_steps:
                    print(f"  • {step}")
                print()

            print("=" * 60 + "\n")

            deps.research_history.append({
                "timestamp": brief.generated_at,
                "query": topic,
                "summary": brief.brief,
                "source_type": research_result.source_type,
            })

        except Exception as e:
            print(f"\nPipeline error: {str(e)}\n")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == '--load':
        docs_folder = sys.argv[2] if len(sys.argv) > 2 else "./docs"
        print(f"Pre-loading documents from: {docs_folder}")

    interactive_chat()
