import os
import time
import random
import smtplib
import getpass
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from crewai import Agent, Task, Crew
from crewai.tools import BaseTool
from langchain_groq import ChatGroq
from duckduckgo_search import DDGS
from playwright.sync_api import sync_playwright
from typing import Type
from pydantic import BaseModel, Field
from datetime import datetime
import logging

# tcos ewbm lsaa bwxa

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set your Groq API key
os.environ["GROQ_API_KEY"] = ""

# Enhanced Groq LLM with better rate limiting
def create_groq_llm_with_retries():
    return ChatGroq(
        model="groq/llama-3.3-70b-versatile",  # Correct model name
        groq_api_key=os.environ["GROQ_API_KEY"],
        temperature=0.1,
        max_tokens=2048,  # Reduced to manage rate limits better
        timeout=30,
        max_retries=3,
        retry_delay=2.0
    )

groq_llm = create_groq_llm_with_retries()

# Rate limiting utility functions
def intelligent_delay(min_delay=1, max_delay=3):
    """Smart delay with random jitter to avoid thundering herd"""
    delay = random.uniform(min_delay, max_delay)
    time.sleep(delay)
    logger.info(f"Applied {delay:.2f}s delay for rate limiting")

def exponential_backoff(attempt, base_delay=1, max_delay=30):
    """Exponential backoff for retries"""
    delay = min(base_delay * (2 ** attempt), max_delay)
    time.sleep(delay)
    logger.info(f"Exponential backoff: {delay}s (attempt {attempt + 1})")

# Enhanced DuckDuckGo Search Tool with delays
class DDGSearchInput(BaseModel):
    query: str = Field(..., description="Search query")
    max_results: int = Field(3, description="Maximum number of results (reduced for rate limiting)")

class EnhancedDDGSearchTool(BaseTool):
    name: str = "DuckDuckGo Search"
    description: str = "Search the web using DuckDuckGo for current information"
    args_schema: Type[BaseModel] = DDGSearchInput

    def _run(self, query: str, max_results: int = 3) -> str:
        try:
            logger.info(f"Searching for: {query}")
            intelligent_delay(1, 2)  # Delay before search
            
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=max_results))
                
            formatted_results = []
            for i, result in enumerate(results, 1):
                formatted_results.append(
                    f"Result {i}:\n"
                    f"Title: {result.get('title', 'N/A')}\n"
                    f"URL: {result.get('href', 'N/A')}\n"
                    f"Description: {result.get('body', 'N/A')[:200]}...\n"  # Truncate for token management
                    f"{'='*50}"
                )
            
            intelligent_delay(0.5, 1)  # Delay after search
            return "\n\n".join(formatted_results) if formatted_results else "No results found."
        except Exception as e:
            logger.error(f"Search error: {str(e)}")
            return f"Search error: {str(e)}"

# Enhanced Playwright Tool with better error handling and delays
class PlaywrightInput(BaseModel):
    action: str = Field(..., description="Action: 'scrape_content', 'scrape_links', 'get_title'")
    url: str = Field(..., description="URL to navigate to")
    selector: str = Field(None, description="CSS selector for specific elements")

class EnhancedPlaywrightTool(BaseTool):
    name: str = "Web Scraper"
    description: str = "Extract content from websites using browser automation"
    args_schema: Type[BaseModel] = PlaywrightInput

    def _run(self, action: str, url: str, selector: str = None) -> str:
        try:
            logger.info(f"Scraping {url} with action: {action}")
            intelligent_delay(1, 2)  # Delay before scraping
            
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                context = browser.new_context(
                    user_agent='Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
                )
                page = context.new_page()
                
                # Navigate with retries
                for attempt in range(3):
                    try:
                        page.goto(url, wait_until="domcontentloaded", timeout=10000)
                        break
                    except Exception as e:
                        if attempt == 2:
                            raise e
                        exponential_backoff(attempt, base_delay=1)
                
                result = ""
                
                if action == "scrape_content":
                    if selector:
                        elements = page.query_selector_all(selector)
                        texts = [elem.text_content().strip() for elem in elements if elem.text_content()]
                        result = "\n".join(texts[:5])[:1000]  # Limit content for token management
                    else:
                        content_selectors = [
                            "main", "article", ".content", "#content", 
                            ".post", ".entry-content", "p"
                        ]
                        for sel in content_selectors:
                            elements = page.query_selector_all(sel)
                            if elements:
                                texts = [elem.text_content().strip() for elem in elements[:3]]
                                result = "\n\n".join([t for t in texts if len(t) > 50])[:1000]
                                break
                
                elif action == "scrape_links":
                    links = page.query_selector_all("a[href]")[:10]  # Limit links
                    link_data = []
                    for link in links:
                        href = link.get_attribute("href")
                        text = link.text_content().strip()
                        if href and text and len(text) > 3:
                            link_data.append(f"Link: {text[:50]} -> {href}")
                    result = "\n".join(link_data)
                
                elif action == "get_title":
                    result = page.title()
                
                browser.close()
                intelligent_delay(0.5, 1)  # Delay after scraping
                return result if result else f"No content extracted from {url}"
                
        except Exception as e:
            logger.error(f"Browser automation error: {str(e)}")
            return f"Browser automation error: {str(e)}"
        
# Email sending function
def send_research_email(content, topic, recipient_email, sender_email=None, sender_password=None):
    """
    Send research results via email
    """
    try:
        if not sender_email:
            sender_email = input("📧 Enter your Gmail address: ").strip()
        
        if not sender_password:
            sender_password = getpass.getpass("🔐 Enter your Gmail app password: ")
        
        print("📤 Sending email...")
        
        # Create message
        message = MIMEMultipart()
        message["From"] = sender_email
        message["To"] = recipient_email
        message["Subject"] = f"Research Results: {topic}"
        
        # Email body
        email_body = f"""
Research Results for: {topic}
Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

{'-' * 60}

{content}

{'-' * 60}
This research was generated using AI-powered web research tools.
        """
        
        message.attach(MIMEText(email_body, "plain"))
        
        # Send email
        with smtplib.SMTP("smtp.gmail.com", 587) as server:
            server.starttls()
            server.login(sender_email, sender_password)
            server.send_message(message)
        
        print(f"✅ Email sent successfully to {recipient_email}")
        return True
        
    except Exception as e:
        print(f"❌ Failed to send email: {str(e)}")
        print("\n💡 Troubleshooting tips:")
        print("1. Make sure you're using an App Password, not your regular Gmail password")
        print("2. Enable 2-Step Verification in your Google Account")
        print("3. Generate an App Password at: https://myaccount.google.com/apppasswords")
        return False


def ask_send_email(content, topic):
    """
    Ask user if they want to send the research results via email
    """
    print("\n" + "=" * 55)
    print("📧 EMAIL RESEARCH RESULTS")
    print("=" * 55)
    
    # Show a preview of the content
    preview = content[:300] + "..." if len(content) > 300 else content
    print("\n📋 Research Preview:")
    print("-" * 30)
    print(preview)
    print("-" * 30)
    
    # Ask for confirmation
    while True:
        response = input("\n❓ Do you want to send this research via email? (y/n): ").strip().lower()
        
        if response in ['y', 'yes']:
            recipient_email = input("📨 Enter recipient email address: ").strip()
            
            if recipient_email and "@" in recipient_email:
                success = send_research_email(content, topic, recipient_email)
                if success:
                    print(f"🎉 Research results sent to {recipient_email}")
                else:
                    print("❌ Email sending failed. Results saved locally.")
                break
            else:
                print("❌ Please enter a valid email address.")
                
        elif response in ['n', 'no']:
            print("📄 Research results displayed above only.")
            break
        else:
            print("❓ Please enter 'y' for yes or 'n' for no.")

# Initialize tools
search_tool = EnhancedDDGSearchTool()
browser_tool = EnhancedPlaywrightTool()

# Create Research Agent with reduced iterations
researcher_agent = Agent(
    role="Senior Web Researcher",
    goal="Search for comprehensive information about given topics and extract detailed content from relevant websites",
    backstory="""You are an expert web researcher. Be concise and efficient in your research to respect API rate limits.""",
    tools=[search_tool, browser_tool],
    llm=groq_llm,
    verbose=True,
    max_iter=3,  # Reduced iterations for better rate limiting
    memory=True
)

# Create Analysis Agent with reduced scope
analyst_agent = Agent(
    role="Content Analyst",
    goal="Analyze and synthesize research findings into concise, well-structured reports",
    backstory="""You are a skilled content analyst who provides clear, concise insights efficiently.""",
    tools=[],
    llm=groq_llm,
    verbose=True,
    max_iter=2,  # Limited iterations
    memory=True
)

# Define Tasks with clearer constraints
research_task = Task(
    description="""
    Research the topic: {topic}
    
    Efficient research process:
    1. Search for current information about {topic} (limit to 3 results)
    2. Visit 1-2 most relevant websites
    3. Extract key facts and recent developments
    4. Be concise to manage token limits
    
    Provide focused findings with sources.
    """,
    expected_output="""A concise research report with:
    - Key findings about the topic
    - Important recent developments
    - Source URLs for verification
    - Limited to essential information only""",
    agent=researcher_agent
)

analysis_task = Task(
    description="""
    Analyze the research findings from the previous task about {topic}.
    
    Create a brief analysis:
    1. Summary of key findings
    2. Important trends identified
    3. Practical implications
    4. Clear conclusions
    """,
    expected_output="""A structured analytical report with:
    - Executive summary
    - Key insights
    - Practical implications
    - Clear conclusions""",
    agent=analyst_agent,
    context=[research_task]
)

# Create Crew with enhanced error handling
research_crew = Crew(
    agents=[researcher_agent, analyst_agent],
    tasks=[research_task, analysis_task],
    verbose=True,
    memory=True,
    embedder={
        "provider": "huggingface",
        "config": {
            "model": "sentence-transformers/all-MiniLM-L6-v2"
        }
    }
)

# Enhanced main execution with comprehensive retry logic
def main():
    print("🚀 Enhanced CrewAI Research Assistant")
    print("🔥 Using Llama 4 Scout with Rate Limiting")
    print("=" * 55)
    
    # Get research topic
    topic = input("\n📝 Enter your research topic: ").strip()
    
    if not topic:
        print("❌ Please provide a valid research topic.")
        return
    
    print(f"\n🔍 Starting research on: {topic}")
    print("⏳ This may take 3-5 minutes due to rate limiting...")
    print("=" * 55)
    
    max_retries = 5
    base_delay = 30  # Start with 30 seconds for rate limit errors
    
    for attempt in range(max_retries):
        try:
            logger.info(f"Attempt {attempt + 1}/{max_retries}")
            
            # Add initial delay for rate limiting
            if attempt > 0:
                exponential_backoff(attempt, base_delay)
            
            # Execute the crew
            start_time = datetime.now()
            result = research_crew.kickoff(inputs={"topic": topic})
            end_time = datetime.now()
            
            # Success!
            print("\n" + "=" * 55)
            print("✅ RESEARCH COMPLETE")
            print(f"⏱️  Total time: {end_time - start_time}")
            print("=" * 55)
            print(result)
            ask_send_email(str(result), topic)

            return
            
        except Exception as e:
            error_msg = str(e).lower()
            
            if "rate_limit" in error_msg or "ratelimit" in error_msg:
                if attempt < max_retries - 1:
                    # Extract wait time if available
                    try:
                        import re
                        wait_match = re.search(r'(\d+\.?\d*)s', str(e))
                        if wait_match:
                            wait_time = float(wait_match.group(1)) + 5
                        else:
                            wait_time = base_delay * (2 ** attempt)
                    except:
                        wait_time = base_delay * (2 ** attempt)
                    
                    print(f"⚠️ Rate limit hit. Waiting {wait_time:.1f}s before retry {attempt + 2}/{max_retries}...")
                    time.sleep(wait_time)
                    continue
                else:
                    print("❌ Max retries reached due to rate limits.")
                    print("💡 Consider upgrading to Groq Developer Tier for 10x higher limits")
                    print("🔗 Visit: https://console.groq.com/settings/billing")
            else:
                print(f"\n❌ Error during research: {str(e)}")
                break
    
    print("\n💡 Troubleshooting tips:")
    print("1. Wait longer before retrying")
    print("2. Consider upgrading to Groq Developer Tier")
    print("3. Try a shorter, simpler research topic")
    print("4. Check your internet connectivity")

if __name__ == "__main__":
    main()
