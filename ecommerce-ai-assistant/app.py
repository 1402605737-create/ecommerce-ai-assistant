import os
import sys
from typing import List, Dict

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import streamlit as st
import pandas as pd
from langchain_core.messages import HumanMessage, AIMessage

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)

from src.vector_store import get_or_create_vector_store
from src.rag_chain import create_rag_chain
from src.agent import create_agent_executor
from src.feedback import save_feedback, get_stats

st.set_page_config(
    page_title="AI电商导购助手 - 小购",
    page_icon="🛒",
    layout="centered",
)

tab1, tab2 = st.tabs(["💬 对话", "📊 数据看板"])

if "messages" not in st.session_state:
    st.session_state.messages = []

if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None

if "agent" not in st.session_state:
    st.session_state.agent = None

if "vs_ready" not in st.session_state:
    st.session_state.vs_ready = False

if "mode" not in st.session_state:
    st.session_state.mode = "RAG"

if "use_streaming" not in st.session_state:
    st.session_state.use_streaming = True

if "use_biz_ranking" not in st.session_state:
    st.session_state.use_biz_ranking = False

if "feedback_given" not in st.session_state:
    st.session_state.feedback_given = {}

with st.sidebar:
    st.header("⚙️ 设置")

    api_key = st.text_input(
        "DeepSeek API Key",
        value=os.getenv("DEEPSEEK_API_KEY", ""),
        type="password",
        help="在 https://platform.deepseek.com 获取 API Key",
    )

    if api_key:
        os.environ["DEEPSEEK_API_KEY"] = api_key

    st.divider()

    st.session_state.mode = st.radio(
        "对话模式",
        ["RAG", "Agent"],
        help="RAG: 纯检索增强生成 | Agent: AI自主调用工具（查价/查库存/查优惠券）",
    )

    st.divider()

    st.session_state.use_streaming = st.checkbox(
        "流式输出（打字机效果）",
        value=True,
        help="开启后回复会逐字显示，体验更好但略微增加延迟",
    )

    if st.session_state.mode == "RAG":
        st.session_state.use_biz_ranking = st.checkbox(
            "业务指标排序（按销量/利润/评分综合排序）",
            value=False,
            help="开启后检索结果会综合考虑产品的商业价值，而非纯语义匹配",
        )

    st.divider()

    if st.button("🚀 初始化系统", type="primary", use_container_width=True):
        if not api_key:
            st.error("请先输入 DeepSeek API Key")
        else:
            with st.spinner("正在初始化向量数据库（首次运行需下载模型约400MB，镜像加速中）..."):
                try:
                    vector_store = get_or_create_vector_store()
                    st.session_state.rag_chain = create_rag_chain(
                        vector_store,
                        use_business_ranking=st.session_state.use_biz_ranking,
                        streaming=st.session_state.use_streaming,
                    )
                    st.session_state.agent, _ = create_agent_executor(vector_store)
                    st.session_state.vs_ready = True
                    st.success("系统初始化完成！可以开始对话了。")
                except Exception as e:
                    st.error(f"初始化失败：{e}")

    if st.session_state.vs_ready:
        mode_label = "Agent 模式 🤖" if st.session_state.mode == "Agent" else "RAG 模式 📚"
        extra = []
        if st.session_state.use_streaming:
            extra.append("流式")
        if st.session_state.use_biz_ranking and st.session_state.mode == "RAG":
            extra.append("业务排序")
        extra_str = " | " + " + ".join(extra) if extra else ""
        st.success(f"✅ 系统已就绪 - {mode_label}{extra_str}")

    st.divider()
    st.markdown("""
    **💡 试试这样问：**
    - 推荐一款拍照好的手机
    - 500元以内有什么好的降噪耳机
    - 适合跑步的智能手表推荐
    - 对比小米14 Pro和华为Mate 60 Pro
    - 学生党适合什么手机和手表组合？
    """)

    st.divider()
    if st.session_state.mode == "Agent":
        st.caption("🤖 **Agent 模式** - AI 可自主调用查价/查库存/查券工具")
    else:
        biz_str = " + 业务指标排序" if st.session_state.use_biz_ranking else ""
        st.caption(f"📚 **RAG 模式** - 基于产品知识库的检索增强生成{biz_str}")
    st.caption("**品类：** 手机 | 耳机 | 手表")
    st.caption("**技术栈：** LangChain | ChromaDB | DeepSeek | Streamlit")


with tab1:
    st.title("🛒 AI 电商导购助手")
    st.caption("基于 LangChain + RAG / Agent 的智能商品咨询与推荐系统")

    if st.button("🧹 清空对话"):
        st.session_state.messages = []
        st.session_state.feedback_given = {}
        st.rerun()

    for idx, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and idx not in st.session_state.feedback_given:
                col1, col2, col3 = st.columns([1, 1, 8])
                msg_idx = idx
                with col1:
                    if st.button("👍", key=f"like_{idx}", help="回答有帮助"):
                        save_feedback(
                            mode=st.session_state.mode,
                            question=st.session_state.messages[idx - 1]["content"] if idx > 0 else "",
                            answer=message["content"],
                            rating="like",
                        )
                        st.session_state.feedback_given[msg_idx] = "like"
                        st.rerun()
                with col2:
                    if st.button("👎", key=f"dislike_{idx}", help="回答需要改进"):
                        save_feedback(
                            mode=st.session_state.mode,
                            question=st.session_state.messages[idx - 1]["content"] if idx > 0 else "",
                            answer=message["content"],
                            rating="dislike",
                        )
                        st.session_state.feedback_given[msg_idx] = "dislike"
                        st.rerun()
            elif message["role"] == "assistant" and idx in st.session_state.feedback_given:
                feedback_val = st.session_state.feedback_given[idx]
                st.caption("✅ 已评价" if feedback_val == "like" else "📝 已反馈")

    if prompt := st.chat_input("输入你想咨询的商品问题..."):
        if not st.session_state.vs_ready:
            st.error("请先在侧边栏点击「初始化系统」按钮")
            st.stop()

        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            if st.session_state.mode == "Agent":
                status_text = "🤖 Agent 正在思考和调用工具..."
                with st.spinner(status_text):
                    try:
                        messages = []
                        for msg in st.session_state.messages[:-1]:
                            if msg["role"] == "user":
                                messages.append(HumanMessage(content=msg["content"]))
                            elif msg["role"] == "assistant":
                                messages.append(AIMessage(content=msg["content"]))
                        messages.append(HumanMessage(content=prompt))

                        if st.session_state.use_streaming:
                            response_placeholder = st.empty()
                            full_response = ""
                            for chunk in st.session_state.agent.stream(
                                {"messages": messages},
                                stream_mode="messages",
                            ):
                                if (
                                    isinstance(chunk, tuple) and len(chunk) == 2
                                    and isinstance(chunk[0], AIMessage)
                                ):
                                    content = chunk[0].content
                                    if content and isinstance(content, str):
                                        full_response += content
                                    response_placeholder.markdown(full_response + "▌")
                                elif isinstance(chunk, AIMessage):
                                    content = chunk.content
                                    if content and isinstance(content, str):
                                        full_response += content
                                        response_placeholder.markdown(full_response + "▌")
                                elif isinstance(chunk, list) and len(chunk) > 0:
                                    msg = chunk[0]
                                    if isinstance(msg, AIMessage) and msg.content:
                                        content = msg.content
                                        if isinstance(content, str):
                                            full_response += content
                                            response_placeholder.markdown(full_response + "▌")

                            if not full_response:
                                full_response = "抱歉，未能生成回复。"
                            response_placeholder.markdown(full_response)
                            answer = full_response
                            result = {"messages": messages}
                        else:
                            result = st.session_state.agent.invoke({"messages": messages})
                            all_msgs = result.get("messages", [])
                            agent_messages = [
                                m for m in all_msgs
                                if isinstance(m, AIMessage) and m.content
                            ]
                            answer = agent_messages[-1].content if agent_messages else "抱歉，未能生成回复。"
                            st.markdown(answer)

                        st.session_state.messages.append(
                            {"role": "assistant", "content": answer}
                        )
                    except Exception as e:
                        error_msg = f"抱歉，系统出错了：{e}"
                        st.error(error_msg)
                        st.session_state.messages.append(
                            {"role": "assistant", "content": error_msg}
                        )
            else:
                if st.session_state.use_streaming:
                    response_placeholder = st.empty()
                    full_response = ""
                    try:
                        chat_history_data = [
                            (msg["content"], st.session_state.messages[i + 1]["content"])
                            for i, msg in enumerate(st.session_state.messages[:-1])
                            if msg["role"] == "user"
                            and i + 1 < len(st.session_state.messages)
                            and st.session_state.messages[i + 1]["role"] == "assistant"
                        ]

                        for chunk in st.session_state.rag_chain.stream({
                            "input": prompt,
                            "chat_history": chat_history_data,
                        }):
                            if "answer" in chunk:
                                full_response += chunk["answer"]
                                response_placeholder.markdown(full_response + "▌")

                        answer = full_response
                        response_placeholder.markdown(answer)
                        st.session_state.messages.append(
                            {"role": "assistant", "content": answer}
                        )
                    except Exception as e:
                        error_msg = f"抱歉，系统出错了：{e}"
                        st.error(error_msg)
                        st.session_state.messages.append(
                            {"role": "assistant", "content": error_msg}
                        )
                else:
                    with st.spinner("正在分析..."):
                        try:
                            chat_history_data = [
                                (msg["content"], st.session_state.messages[i + 1]["content"])
                                for i, msg in enumerate(st.session_state.messages[:-1])
                                if msg["role"] == "user"
                                and i + 1 < len(st.session_state.messages)
                                and st.session_state.messages[i + 1]["role"] == "assistant"
                            ]

                            result = st.session_state.rag_chain.invoke({
                                "input": prompt,
                                "chat_history": chat_history_data,
                            })

                            answer = result["answer"]
                            st.markdown(answer)

                            with st.expander("📎 参考来源"):
                                seen = set()
                                for doc in result.get("context", []):
                                    product_id = doc.metadata.get("product_id", "")
                                    product_name = doc.metadata.get("name", "未知产品")
                                    brand = doc.metadata.get("brand", "")
                                    price = doc.metadata.get("price", "")
                                    category = doc.metadata.get("category", "")
                                    weight = doc.metadata.get("weight_score", "")
                                    sales = doc.metadata.get("monthly_sales", "")

                                    if product_id not in seen:
                                        seen.add(product_id)
                                        biz_info = f" | {category}" if category else ""
                                        st.caption(
                                            f"**{product_name}** | {brand} | ¥{price}{biz_info}"
                                        )

                            st.session_state.messages.append(
                                {"role": "assistant", "content": answer}
                            )

                        except Exception as e:
                            error_msg = f"抱歉，系统出错了：{e}"
                            st.error(error_msg)
                            st.session_state.messages.append(
                                {"role": "assistant", "content": error_msg}
                            )


with tab2:
    st.title("📊 数据分析看板")
    st.caption("用户反馈 & 系统运行数据")

    if st.button("🔄 刷新数据"):
        st.rerun()

    stats = get_stats()

    if stats["total"] == 0:
        st.info("暂无反馈数据。在对话标签页中与AI互动后，点击 👍/👎 即可收集反馈数据。")
        st.stop()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("总反馈数", stats["total"])
    with col2:
        st.metric("满意度", f"{stats['satisfaction_rate']}%",
                  delta=f"👍{stats['like_count']} 👎{stats['dislike_count']}")
    with col3:
        rag_rate = round(stats["rag_like"] / stats["rag_total"] * 100, 1) if stats["rag_total"] > 0 else 0
        st.metric("RAG满意度", f"{rag_rate}%")
    with col4:
        agent_rate = round(stats["agent_like"] / stats["agent_total"] * 100, 1) if stats["agent_total"] > 0 else 0
        st.metric("Agent满意度", f"{agent_rate}%")

    st.divider()

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("📈 满意度趋势")
        if stats["daily_trend"]:
            trend_data = []
            for d in stats["daily_trend"]:
                total_day = d["like"] + d["dislike"]
                rate = round(d["like"] / total_day * 100, 1) if total_day > 0 else 0
                trend_data.append({"日期": d["day"], "满意度(%)": rate})
            df_trend = pd.DataFrame(trend_data)
            st.line_chart(df_trend.set_index("日期"))
        else:
            st.info("暂无趋势数据")

    with col_right:
        st.subheader("🏷️ 热门品类")
        if stats["by_category"]:
            cat_data = {r["category"]: r["cnt"] for r in stats["by_category"]}
            st.bar_chart(cat_data)
        else:
            st.info("暂无品类数据")

    st.divider()
    st.subheader("📝 最近反馈")
    if stats["recent_feedback"]:
        for fb in stats["recent_feedback"][:10]:
            emoji = "👍" if fb["rating"] == "like" else "👎"
            st.caption(
                f"{emoji} [{fb['mode']}] {fb['question'][:80]}..."
                f" — {fb['timestamp'][:16]}"
            )
