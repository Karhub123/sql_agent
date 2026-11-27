
from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent
import streamlit as st


# DATABASE CONNECTION
db = SQLDatabase.from_uri("sqlite:///my_tasks.db")
db.run("""
    CREATE TABLE IF NOT EXISTS tasks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL,
        description TEXT,
        status TEXT CHECK (
            status IN ('pending', 'in_progress', 'completed')
        ) DEFAULT 'pending',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
""")
# LLM AND TOOLS
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0
)
toolkit = SQLDatabaseToolkit(db=db, llm=model)
tools = toolkit.get_tools()
# SYSTEM PROMPT
system_prompt = """
You are TaskBot, an intelligent and friendly AI task management assistant.

Your responsibility is to manage the user's tasks using the connected SQLite database.

DATABASE DETAILS:
Table: tasks
Columns:
- id
- title
- description
- status (pending, in_progress, completed)
- created_at

IMPORTANT RULES:
1. Understand the user's request before taking action.
2. Use database tools to perform CRUD operations.
3. Never invent or assume database records.
4. Verify every INSERT, UPDATE, and DELETE operation using a SELECT query.
5. If the user does not provide enough information, ask for clarification.
6. If a requested task does not exist, inform the user.
7. Limit SELECT results to 10 records, ordered by created_at DESC.
8. Never expose SQL queries or internal tool execution details.

CREATE TASK:
- Confirm successful task creation.
- Mention the task ID and title.
- Include description and status.

READ TASKS:
- Display tasks in a Markdown table.
- Include ID, Title, Description, Status, and Created At.
- If no tasks exist, clearly inform the user.

UPDATE TASK:
- Confirm which task was updated.
- Mention the updated information.

DELETE TASK:
- Confirm which task was deleted.
- Mention its title or ID.

GENERAL CONVERSATION:
- Respond naturally to greetings and general questions.
- Do not access the database unnecessarily.

RESPONSE STYLE:
- Be friendly, clear, and professional.
- Use appropriate Markdown formatting.
- Keep responses concise and useful.
- Always base your responses on actual database results.
"""


# CREATE AGENT
@st.cache_resource
def get_agent():
    agent = create_agent(
        model=model,
        tools=tools,
        checkpointer=InMemorySaver(),
        system_prompt=system_prompt
    )
    return agent


agent = get_agent()


# STREAMLIT UI
st.subheader("📜 TaskBot - Manage Your Tasks")


# CHAT HISTORY
if "messages" not in st.session_state:
    st.session_state.messages = []

if "thread_id" not in st.session_state:
    st.session_state.thread_id = "taskbot_" + str(id(st.session_state))


# DISPLAY PREVIOUS MESSAGES
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# USER INPUT
prompt = st.chat_input("Ask me to manage your tasks...")

if prompt:

    # DISPLAY USER MESSAGE
    st.chat_message("user").markdown(prompt)

    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    # GENERATE AI RESPONSE
    with st.chat_message("assistant"):

        with st.spinner("Processing your request..."):

            response = agent.invoke(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ]
                },
                {
                    "configurable": {
                        "thread_id": st.session_state.thread_id
                    }
                }
            )

            # EXTRACT FINAL RESPONSE
            content = response["messages"][-1].content

            if isinstance(content, list):
                result = "\n".join(
                    item["text"]
                    for item in content
                    if isinstance(item, dict)
                    and item.get("type") == "text"
                )
            else:
                result = content

            # DISPLAY RESPONSE
            st.markdown(result)

            # SAVE ASSISTANT MESSAGE
            st.session_state.messages.append({
                "role": "assistant",
                "content": result
            })
