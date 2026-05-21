import os
from langchain_openai import ChatOpenAI
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from src.business_compressor import BusinessMetricsCompressor


def get_llm(streaming: bool = False):
    return ChatOpenAI(
        model="deepseek-chat",
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url="https://api.deepseek.com/v1",
        temperature=0.7,
        max_tokens=2048,
        streaming=streaming,
    )


def create_rag_chain(vector_store, use_business_ranking: bool = False, streaming: bool = False):
    llm = get_llm(streaming=streaming)
    retriever = vector_store.as_retriever(search_kwargs={"k": 6})

    if use_business_ranking:
        compressor = BusinessMetricsCompressor(
            sales_weight=0.25,
            profit_weight=0.25,
            rating_weight=0.20,
            conversion_weight=0.15,
            score_weight=0.15,
            top_k=4,
        )
        retriever = ContextualCompressionRetriever(
            base_compressor=compressor,
            base_retriever=retriever,
        )

    contextualize_q_system_prompt = (
        "你是一个查询重写助手。根据用户之前的聊天记录，"
        "将用户的最新问题重新表述为一个独立、清晰的问题。"
        "如果不需要重新表述，直接返回原问题。"
        "不要回答问题，只返回重新表述后的问题。\n\n"
        "例如：用户之前问过\u201c有什么拍照好的手机\u201d，现在问\u201c那华为呢\u201d，"
        "你应该输出\u201c华为有什么拍照好的手机\u201d。"
    )

    contextualize_q_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", contextualize_q_system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )

    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_q_prompt
    )

    qa_system_prompt = (
        "你是一个专业的电商导购助手，名字叫\u201c小购\u201d。"
        "你的任务是基于产品信息，帮助用户了解产品、对比产品、做出购买决策。\n\n"
        "目前支持的产品类别：智能手机、真无线耳机、智能手表。\n\n"
        "请严格根据以下产品信息来回答用户的问题。"
        "如果信息不足，诚实地告知用户，不要编造不存在的信息。\n\n"
        "产品信息：\n{context}\n\n"
        "回答要求：\n"
        "1. 使用友好、热情但不浮夸的语气\n"
        "2. 当用户需要对比多个产品时，优先使用表格形式呈现关键参数\n"
        "3. 推荐产品时必须说明推荐理由，结合用户需求\n"
        "4. 如果用户需求不够明确，主动追问关键偏好（预算、品牌、品类、用途等）\n"
        "5. 回答末尾标注信息来源（产品名称即可）\n"
        "6. 当用户没有指定品类时，如果不同品类都能满足需求，可以跨品类推荐"
    )

    qa_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", qa_system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )

    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

    return rag_chain
