import json
import random
import urllib.request
import urllib.error
import urllib.parse
from datetime import datetime


def _simulate_price(product_name):
    base_prices = {
        "iPhone 15 Pro Max": 9999, "iPhone 16": 5999,
        "华为 Mate 60 Pro": 6999, "华为 nova 12 Pro": 3999,
        "小米 14 Pro": 4999, "Redmi K70 Pro": 3299,
        "OPPO Find X7 Ultra": 5999, "vivo X100 Pro": 4999,
        "荣耀 Magic6 Pro": 5699, "三星 Galaxy S24 Ultra": 9699,
        "一加 12": 4299, "realme GT5 Pro": 3399,
    }
    for name, price in base_prices.items():
        if name.lower() in product_name.lower():
            discount = random.randint(0, 300)
            current = price - discount
            return json.dumps({
                "product": name,
                "平台": "京东",
                "原价": price,
                "当前价": current,
                "优惠": discount,
                "更新时间": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "备注": "价格波动频繁，请以实际下单为准"
            }, ensure_ascii=False)
    return json.dumps({"error": f"未找到产品 {product_name} 的实时价格"}, ensure_ascii=False)


def _simulate_stock(product_name, platform):
    stock_status = random.choice(["现货充足", "库存紧张，剩余50件", "暂时缺货，预计3天后到货"])
    return json.dumps({
        "product": product_name,
        "平台": platform,
        "库存状态": stock_status,
        "发货地": random.choice(["北京仓", "上海仓", "广州仓", "成都仓"]),
        "预计送达": "下单后1-3天" if "缺货" not in stock_status else "到货后1-3天",
    }, ensure_ascii=False)


def _simulate_coupons(product_name):
    coupons = random.sample([
        {"类型": "满减券", "优惠": "满1000减50", "有效期": "2025-06-30"},
        {"类型": "平台券", "优惠": "满2000减120", "有效期": "2025-05-31"},
        {"类型": "品牌券", "优惠": "满3000减200", "有效期": "2025-07-15"},
        {"类型": "新人券", "优惠": "满500减80", "有效期": "领券后7天"},
        {"类型": "会员券", "优惠": "95折（最高减100）", "有效期": "长期有效"},
    ], k=random.randint(1, 3))
    return json.dumps({
        "product": product_name,
        "可用优惠券": coupons,
        "提示": "部分优惠券可能互斥，请以结算页为准"
    }, ensure_ascii=False)


def try_real_price_api(product_name):
    try:
        url = f"https://api.oioweb.cn/api/search/price?name={urllib.parse.quote(product_name)}"
        req = urllib.request.Request(url, headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        })
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if data.get("code") == 200 and data.get("result"):
                return json.dumps(data["result"], ensure_ascii=False)
    except Exception:
        pass
    return None


def get_price_tool():
    from langchain.tools import tool

    @tool
    def check_current_price(product_name: str) -> str:
        """查询产品在当前主流电商平台的实时价格和优惠情况。输入参数: product_name - 精确的产品名称"""
        result = try_real_price_api(product_name)
        if result:
            return result
        return _simulate_price(product_name)

    return check_current_price


def get_stock_tool():
    from langchain.tools import tool

    @tool
    def check_stock(product_name: str, platform: str = "京东") -> str:
        """查询产品在指定电商平台的库存状态和发货信息。输入参数: product_name - 产品名称, platform - 平台名称（京东/天猫/拼多多）"""
        return _simulate_stock(product_name, platform)

    return check_stock


def get_coupon_tool():
    from langchain.tools import tool

    @tool
    def search_coupons(product_name: str) -> str:
        """搜索指定产品当前可用的优惠券、满减活动和限时促销信息。输入参数: product_name - 产品名称"""
        return _simulate_coupons(product_name)

    return search_coupons


def get_product_search_tool(retriever):
    from langchain.tools import tool

    @tool
    def search_products(query: str) -> str:
        """在产品知识库中搜索符合用户需求的商品。根据用户描述（如预算、品牌、功能需求）查找匹配的产品。
        输入参数: query - 用户的搜索需求描述，如性能需求、预算范围、品牌偏好等"""
        docs = retriever.invoke(query)
        if not docs:
            return "未找到匹配的产品，请尝试更宽泛的搜索条件。"
        results = []
        for doc in docs:
            name = doc.metadata.get("name", "未知")
            brand = doc.metadata.get("brand", "")
            price = doc.metadata.get("price", "")
            results.append(f"{name} | {brand} | ¥{price}")
        return "找到以下相关产品：\n" + "\n".join(f"- {r}" for r in results)

    return search_products


def create_all_tools(retriever):
    return [
        get_product_search_tool(retriever),
        get_price_tool(),
        get_stock_tool(),
        get_coupon_tool(),
    ]
