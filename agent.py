import os
import asyncio
from typing import Any

import dotenv
from github import Github, Auth
from llama_index.llms.openai import OpenAI
from llama_index.core.tools import FunctionTool
from llama_index.core.workflow import Context
from llama_index.core.agent.workflow import FunctionAgent, AgentWorkflow, AgentOutput, ToolCall, ToolCallResult


dotenv.load_dotenv()

token = os.getenv("GITHUB_TOKEN")
git = Github(auth=Auth.Token(token)) if token else None

full_repo_name = os.getenv("REPOSITORY")
pr_number = os.getenv("PR_NUMBER")

if git is not None:
    repo = git.get_repo(full_repo_name)

def get_pr_details(pr_number: int) -> dict:
    """Useful for getting the details of a pull request given its number.
    Returns the author, title, body, diff_url, state, head_sha and commit SHAs."""
    pull_request = repo.get_pull(pr_number)

    commit_SHAs = []
    commits = pull_request.get_commits()
    for c in commits:
        commit_SHAs.append(c.sha)

    return {
        "author": pull_request.user.login,
        "title": pull_request.title,
        "body": pull_request.body,
        "diff_url": pull_request.diff_url,
        "state": pull_request.state,
        "head_sha": pull_request.head.sha,
        "commit_SHAs": commit_SHAs,
    }


def get_file_contents(file_path: str) -> str:
    """Useful for getting the contents of a file in the repository, given its path."""
    return repo.get_contents(file_path).decoded_content.decode("utf-8")


def get_commit_details(head_sha: str) -> list[dict[str, Any]]:
    """Useful for getting the files changed in ONE commit, given a commit SHA.
    A pull request can have several commits, so call this once for EACH SHA
    in the commit_SHAs list from get_pr_details to get all changed files.
    Returns filename, status, additions, deletions, changes and patch for each file."""
    commit = repo.get_commit(head_sha)
    changed_files: list[dict[str, Any]] = []
    for f in commit.files:
        changed_files.append({
            "filename": f.filename,
            "status": f.status,
            "additions": f.additions,
            "deletions": f.deletions,
            "changes": f.changes,
            "patch": f.patch,
        })
    return changed_files

async def add_context_to_state(ctx: Context, context: str) -> str:
    """Saves the gathered PR context (details, changed files, requested files) to the shared state."""
    current_state = await ctx.store.get("state")
    current_state["gathered_contexts"] = context
    await ctx.store.set("state", current_state)
    return "Context saved to state."


async def add_comment_to_state(ctx: Context, draft_comment: str) -> str:
    """Saves the draft PR review comment to the shared state."""
    current_state = await ctx.store.get("state")
    current_state["review_comment"] = draft_comment
    await ctx.store.set("state", current_state)
    return "Draft comment saved to state."


# ---------- NEW (Stage 4): tool 1, save the final review to the notebook ----------
async def add_final_review_to_state(ctx: Context, final_review: str) -> str:
    """Saves the final, checked PR review to the shared state, before posting it to GitHub."""
    state = await ctx.store.get("state")
    state["final_review"] = final_review
    await ctx.store.set("state", state)
    return "Final review saved to state."


# ---------- NEW (Stage 4): tool 2, post the review on GitHub ----------
def post_review_to_github(pr_number: int, comment: str) -> str:
    """Posts the final review comment on the GitHub pull request with the given number."""
    pull_request = repo.get_pull(pr_number)
    pull_request.create_review(body=comment, event="COMMENT")
    return f"Review posted to GitHub on PR #{pr_number}."


pr_details_tool = FunctionTool.from_defaults(get_pr_details)
file_contents_tool = FunctionTool.from_defaults(get_file_contents)
commit_details_tool = FunctionTool.from_defaults(get_commit_details)
add_context_tool = FunctionTool.from_defaults(add_context_to_state)
add_comment_tool = FunctionTool.from_defaults(add_comment_to_state)
add_final_review_tool = FunctionTool.from_defaults(add_final_review_to_state)
post_review_tool = FunctionTool.from_defaults(post_review_to_github)

llm = OpenAI(
    model=os.getenv("OPENAI_MODEL", "gpt-4.1"),
    api_key=os.getenv("OPENAI_API_KEY"),
    api_base=os.getenv("OPENAI_BASE_URL"),
)


# ---------- AGENT 1: ContextAgent (the researcher) ----------
CONTEXT_AGENT_PROMPT = """You are the context gathering agent. When gathering context, you MUST gather \n:
  - The details: author, title, body, diff_url, state, and head_sha; \n
  - Changed files; \n
  - Any requested for files; \n
Once you gather the requested info, you MUST hand control back to the Commentor Agent.
"""

context_agent = FunctionAgent(
    llm=llm,
    name="ContextAgent",
    description="Gathers all the needed context from GitHub: PR details, changed files and any requested repo files.",
    tools=[pr_details_tool, file_contents_tool, commit_details_tool, add_context_tool],
    system_prompt=CONTEXT_AGENT_PROMPT,
    can_handoff_to=["CommentorAgent"],
)


# ---------- AGENT 2: CommentorAgent (the writer) ----------
COMMENTOR_AGENT_PROMPT = """You are the commentor agent that writes review comments for pull requests as a human reviewer would. \n
Ensure to do the following for a thorough review:
 - Request for the PR details, changed files, and any other repo files you may need from the ContextAgent.
 - Once you have asked for all the needed information, write a good ~200-300 word review in markdown format detailing: \n
    - What is good about the PR? \n
    - Did the author follow ALL contribution rules? What is missing? \n
    - Are there tests for new functionality? If there are new models, are there migrations for them? - use the diff to determine this. \n
    - Are new endpoints documented? - use the diff to determine this. \n
    - Which lines could be improved upon? Quote these lines and offer suggestions the author could implement. \n
 - If you need any additional details, you must hand off to the ContextAgent. \n
 - You must hand off to the ReviewAndPostingAgent once you are done drafting a review. \n
 - You should directly address the author. So your comments should sound like: \n
 "Thanks for fixing this. I think all places where we call quote should be fixed. Can you roll this fix out everywhere?"
"""

commentor_agent = FunctionAgent(
    llm=llm,
    name="CommentorAgent",
    description="Uses the context gathered by the context agent to draft a pull request review comment.",
    tools=[add_comment_tool],
    system_prompt=COMMENTOR_AGENT_PROMPT,
    can_handoff_to=["ContextAgent", "ReviewAndPostingAgent"],
)


# ---------- AGENT 3: ReviewAndPostingAgent (the editor / boss) ----------
REVIEW_AND_POSTING_AGENT_PROMPT = """You are the Review and Posting agent. You must use the CommentorAgent to create a review comment.
Once a review is generated, you need to run a final check and post it to GitHub.
   - The review must: \n
   - Be a ~200-300 word review in markdown format. \n
   - Specify what is good about the PR: \n
   - Did the author follow ALL contribution rules? What is missing? \n
   - Are there notes on test availability for new functionality? If there are new models, are there migrations for them? \n
   - Are there notes on whether new endpoints were documented? \n
   - Are there suggestions on which lines could be improved upon? Are these lines quoted? \n
 If the review does not meet this criteria, you must ask the CommentorAgent to rewrite and address these concerns. \n
 When you are satisfied, post the review to GitHub.
"""

review_and_posting_agent = FunctionAgent(
    llm=llm,
    name="ReviewAndPostingAgent",
    description="Checks the draft review from the CommentorAgent, asks for a rewrite if it misses anything, then saves the final review and posts it to GitHub.",
    tools=[add_final_review_tool, post_review_tool],
    system_prompt=REVIEW_AND_POSTING_AGENT_PROMPT,
    can_handoff_to=["CommentorAgent"],
)


# ---------- THE TEAM: the workflow that runs all three agents ----------
workflow_agent = AgentWorkflow(
    agents=[context_agent, commentor_agent, review_and_posting_agent],
    root_agent=review_and_posting_agent.name,
    initial_state={
        "gathered_contexts": "",
        "review_comment": "",
        "final_review": "",
    },
)

async def main():
    query = f"Write a review for PR number {pr_number}"

    handler = workflow_agent.run(user_msg=query)

    current_agent = None
    async for event in handler.stream_events():
        if hasattr(event, "current_agent_name") and event.current_agent_name != current_agent:
            current_agent = event.current_agent_name
            print(f"Current agent: {current_agent}")
        elif isinstance(event, AgentOutput):
            if event.response.content:
                print("\n\nFinal response:", event.response.content)
            if event.tool_calls:
                print("Selected tools: ", [call.tool_name for call in event.tool_calls])
        elif isinstance(event, ToolCallResult):
            print(f"Output from tool: {event.tool_output}")
        elif isinstance(event, ToolCall):
            print(f"Calling selected tool: {event.tool_name}, with arguments: {event.tool_kwargs}")

    await handler


if __name__ == "__main__":
    asyncio.run(main())
    git.close()