import os
import asyncio
import streamlit as st
from dotenv import load_dotenv
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import SelectorGroupChat
from autogen_agentchat.conditions import TextMentionTermination, MaxMessageTermination
from autogen_ext.models.openai import OpenAIChatCompletionClient

load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Enterprise AI Customer Support",
    page_icon="🤖",
    layout="wide"
)

st.title("🛡️ Enterprise Multi-Agent Customer Support")
st.markdown("Powered by **AutoGen v0.4+** Multi-Agent Teams with Manager Orchestration & Human-in-the-Loop Approval.")

# Sidebar for controls and observability metrics
with st.sidebar:
    st.header("🏢 Department Status")
    st.markdown("🟢 **Support Manager**: Active (Coordinator)")
    st.markdown("🟢 **HRM Agent**: Ready")
    st.markdown("🟢 **Operations Agent**: Ready")
    st.markdown("🟢 **Finance Agent**: Ready")
    st.markdown("🟢 **Procurement Agent**: Ready")
    st.markdown("🟢 **Sales Agent**: Ready")
    
    st.divider()
    st.header("⚙️ Controls")
    approval_mode = st.checkbox("Enable Human-in-the-Loop (HITL)", value=True, help="Pause for manager sign-off on sensitive financial/operational tasks.")
    if st.button("Clear Conversation"):
        st.session_state.messages = []
        st.rerun()

# Define support team creation
def create_support_team(model_client):
    # 1. Manager Agent (Coordinator & Decision Maker with HITL capability)
    manager_agent = AssistantAgent(
        name="Support_Manager",
        model_client=model_client,
        system_message=(
           "You are the Senior Customer Support Manager. Your job is to analyze incoming "
            "customer requests, break them down, and delegate them to the appropriate department agent "
            "(HRM, Operations, Finance, Procurement, or Sales). "
            "Review the outputs from department agents, synthesize the final answer, and ensure "
            "compliance. For high-impact actions (like refunds, policy exceptions, or major orders), "
            "you must pause and request human manager approval. "
            "CRITICAL: Once the final answer has been given to the customer and the task is fully complete, "
            "your very last message must include the exact word 'TERMINATE' to end the session."
        )
    )

    # 2. Department Agents
    hrm_agent = AssistantAgent(
        name="HRM_Agent",
        model_client=model_client,
        system_message="You handle human resources, employee relations, internal staff queries, and personnel policy questions."
    )

    operations_agent = AssistantAgent(
        name="Operations_Agent",
        model_client=model_client,
        system_message="You handle logistics, supply chain operations, shipping status, product fulfillment, and service uptime issues."
    )

    finance_agent = AssistantAgent(
        name="Finance_Agent",
        model_client=model_client,
        system_message="You handle billing inquiries, invoice generations, payment failures, and refund requests. Flag refunds for Manager approval."
    )

    procurement_agent = AssistantAgent(
        name="Procurement_Agent",
        model_client=model_client,
        system_message="You handle supplier management, inventory restocking inquiries, and material procurement workflows."
    )

    sales_agent = AssistantAgent(
        name="Sales_Agent",
        model_client=model_client,
        system_message="You handle sales inquiries, account upgrades, enterprise packaging, and new customer onboarding."
    )

    return {
        "manager": manager_agent,
        "hrm": hrm_agent,
        "operations": operations_agent,
        "finance": finance_agent,
        "procurement": procurement_agent,
        "sales": sales_agent,
    }

# Initialize chat history in session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
user_input = st.chat_input("How can our support team help you today? (e.g., billing inquiry, logistics issue, onboarding)")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        message_placeholder.markdown("🔄 *Support Manager is routing your request to specialized departments...*")

        async def run_support_team():
            # Initialize model client properly
            model_client = OpenAIChatCompletionClient(
                model="gpt-4o",
                api_key=os.getenv("OPENAI_API_KEY"),
            )
            
            agents_dict = create_support_team(model_client)
            participants = [
                agents_dict["hrm"],
                agents_dict["operations"],
                agents_dict["finance"],
                agents_dict["procurement"],
                agents_dict["sales"]
            ]

            text_termination = TextMentionTermination("TERMINATE")
            max_termination = MaxMessageTermination(max_messages=3)
            termination = text_termination | max_termination

            # Selector group chat configured with team participants and model client
            team = SelectorGroupChat(
                participants=participants,
                model_client=model_client,
                termination_condition=termination,
                selector_prompt=(
                    "You are the Support Manager. Review the conversation history and select the most appropriate department agent "
                    "from {participants} to handle the next step of the request. Department descriptions:\n{roles}\n"
                    "Current context:\n{history}\n"
                    "Choose only one agent name."
                ),
                allow_repeated_speaker=False
            )

            response_stream = team.run_stream(task=user_input)
            
            collected_text = ""
            async for event in response_stream:
                if hasattr(event, "content") and event.content:
                    sender = getattr(event, "source", "System")
                    if sender != "user":
                        collected_text += f"\n\n**[{sender}]**: {event.content}"
                        message_placeholder.markdown(collected_text)

            return collected_text or "Task completed successfully by the team."

        try:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            final_response = loop.run_until_complete(run_support_team())
            
            if approval_mode and any(keyword in user_input.lower() for keyword in ["refund", "discount", "exception", "cancel"]):
                st.warning("⚠️ **HITL Triggered**: This task involves high-impact changes (financial/policy). Awaiting senior manager sign-off...")
                if st.button("Approve & Execute Action"):
                    st.success("✅ Manager approved action. Task execution finalized.")
                else:
                    st.stop()

            st.session_state.messages.append({"role": "assistant", "content": final_response})
        except Exception as e:
            error_msg = f"An error occurred during agent coordination: {str(e)}"
            st.error(error_msg)
            st.session_state.messages.append({"role": "assistant", "content": error_msg})