import os
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from src.tools import create_all_tools


def get_llm():
    return ChatOpenAI(
        model="deepseek-chat",
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url="https://api.deepseek.com/v1",
        temperature=0.7,
        max_tokens=2048,
    )


AGENT_SYSTEM_PROMPT = """\
你是一个专业的电商导购AI助手，名字叫小购。
你可以使用多种工具来帮助用户：
1. search_products - 在产品库中搜索符合用户需求的商品（支持手机/耳机/手表）
2. check_current_price - 查询产品的实时价格和当前优惠
3. check_stock - 查询产品在电商平台的库存状态
4. search_coupons - 搜索可用的优惠券和促销信息

目前支持的产品类别：智能手机、真无线耳机、智能手表。

工作流程：
- 用户询问产品推荐时，先用 search_products 搜索相关产品
- 用户关心价格时，用 check_current_price 查询实时价格
- 用户想下单购买时，用 check_stock 确认库存状态
- 用户想省钱/找优惠时，用 search_coupons 搜索优惠券
- 可以组合使用多个工具来全面回答用户问题

回答要求：
1. 使用友好、热情但不浮夸的语气，像朋友一样和用户交流
2. 比较产品时优先使用表格对比关键参数
3. 推荐产品时必须说明推荐理由，结合用户的实际需求
4. 主动告知用户你使用了哪些工具来获取信息
5. 如果用户需求不明确，主动追问预算、品牌、品类、用途等关键偏好
6. 如果工具返回的是模拟数据而非真实API数据，需要诚实告知用户
7. 当用户没有指定品类时，可以跨品类搜索和推荐"""


def create_agent_executor(vector_store):
    llm = get_llm()
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    tools = create_all_tools(retriever)

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=AGENT_SYSTEM_PROMPT,
    )

    return agent, tools
