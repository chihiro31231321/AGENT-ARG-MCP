from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


OUT = Path(r"D:\1\简历\李亮的简历3_Agent实习优化_v2.docx")


def set_run_font(run, size=10.5, bold=False, color="333333"):
    run.font.name = "Arial"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor.from_string(color)


def add_line(paragraph, color="333333", size="6"):
    p = paragraph._p
    pPr = p.get_or_add_pPr()
    pBdr = pPr.find(qn("w:pBdr"))
    if pBdr is None:
        pBdr = OxmlElement("w:pBdr")
        pPr.append(pBdr)
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), size)
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), color)
    pBdr.append(bottom)


def add_heading(doc: Document, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    run = p.add_run(text)
    set_run_font(run, size=12, bold=True, color="222222")
    add_line(p)
    return p


def add_text(doc: Document, text: str, size=9.5, bold=False, color="444444", left_indent=0):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.line_spacing = 1.08
    if left_indent:
        p.paragraph_format.left_indent = Pt(left_indent)
    run = p.add_run(text)
    set_run_font(run, size=size, bold=bold, color=color)
    return p


def add_bullet(doc: Document, text: str):
    return add_text(doc, "· " + text, size=9.3, color="444444", left_indent=6)


def add_numbered(doc: Document, idx: int, text: str):
    return add_text(doc, f"{idx}. {text}", size=9.15, color="444444", left_indent=6)


def add_title_row(doc: Document, left: str, right: str = ""):
    table = doc.add_table(rows=1, cols=2)
    table.autofit = False
    table.columns[0].width = Cm(12.5)
    table.columns[1].width = Cm(4.5)
    for cell in table._cells:
        cell.margin_top = 0
        cell.margin_bottom = 0
        cell.margin_left = 0
        cell.margin_right = 0
    p1 = table.cell(0, 0).paragraphs[0]
    p1.paragraph_format.space_after = Pt(0)
    r1 = p1.add_run(left)
    set_run_font(r1, size=10.2, bold=True, color="333333")
    p2 = table.cell(0, 1).paragraphs[0]
    p2.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r2 = p2.add_run(right)
    set_run_font(r2, size=9.5, color="333333")
    return table


def build():
    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Cm(0.8)
    sec.bottom_margin = Cm(0.8)
    sec.left_margin = Cm(1.35)
    sec.right_margin = Cm(1.35)

    styles = doc.styles
    styles["Normal"].font.name = "Arial"
    styles["Normal"]._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    styles["Normal"].font.size = Pt(9.5)

    # Header
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run("李亮")
    set_run_font(r, size=16, bold=True, color="222222")

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run("22岁  |  硕士  |  18327843219  |  3401229576@qq.com")
    set_run_font(r, size=10, color="333333")

    add_heading(doc, "教育背景")
    add_title_row(doc, "西安理工大学 - 计算机技术 - 硕士", "2024-09 ~ 2027-07")
    add_text(doc, "专业成绩：GPA 2.56/4（专业前20%）", size=9.3, bold=True)
    add_bullet(doc, "2024学年硕士研究生学校学业奖学金")
    add_bullet(doc, "2024年西安理工大学课外学术科技作品特等奖；2025年中国国际大学生创新大赛西安理工校级二等奖")
    add_bullet(doc, "西安理工大学第十五届“挑战杯”中国大学生创业计划银奖")

    add_title_row(doc, "湖北理工学院 - 计算机科学与技术 - 本科", "2020-09 ~ 2024-07")
    add_text(doc, "专业成绩：GPA 2.2/4（专业前30%）", size=9.3, bold=True)
    add_bullet(doc, "2022年大学生创新创业计划校级三等奖；2021年“互联网+”创新创业大赛校级三等奖")

    add_heading(doc, "项目经验")
    add_title_row(doc, "Agent-RAG-MCP 智能问答与代码助手", "2026-04 ~ 至今")
    add_text(
        doc,
        "技术栈：Python + Streamlit + MCP + LangGraph + LangChain Core + Chroma + BM25 + DeepSeek + 阿里云百炼",
        size=9.2,
        color="444444",
    )
    add_text(
        doc,
        "项目描述：该项目围绕智能问答和代码助手场景展开，将 Agent 的任务编排能力与独立 RAG 检索服务进行拆分，通过 MCP 完成工具调用和知识库访问。系统支持网页端问答、知识库检索、Agent 工具调用链路展示，并补充了 LangGraph 多 Agent 协作流程用于对比不同 Agent 编排方式。",
        size=9.1,
        color="444444",
    )
    add_text(doc, "职责描述：", size=9.2, bold=True, color="333333")
    add_numbered(
        doc,
        1,
        "梳理原 Agent 与 RAG 代码结构，将知识库能力从 Agent 内部逻辑中拆出，保留 Agent 负责推理、工具选择和上下文组织，RAG Engine 负责文档分块、向量化、检索和结果组织。",
    )
    add_numbered(
        doc,
        2,
        "实现 MCP Bridge 调用链路，将 RAG 侧 query_knowledge_hub 封装为 Agent 可调用的 query_knowledge 工具，处理子进程启动、JSON-RPC 请求、中文编码和异常返回等问题。",
    )
    add_numbered(
        doc,
        3,
        "在检索侧接入 Chroma 向量库、BM25 关键词检索和 RRF 融合排序，使用阿里云百炼 text-embedding-v4 完成文本向量化，配合 DeepSeek 完成回答生成。",
    )
    add_numbered(
        doc,
        4,
        "基于 LangGraph 增加 Router、RAG Agent、General Agent、Verifier 等节点，完成简单多 Agent 协作流程；其中 RAG Agent 通过 LangChain StructuredTool 复用同一套 MCP 检索工具。",
    )
    add_numbered(
        doc,
        5,
        "搭建 Streamlit Web Chat 和 RAG Dashboard，支持 Direct RAG、自研 ReAct Agent、LangGraph Agent 三种模式，便于观察工具调用链路、检索结果和后续评测数据。",
    )
    add_numbered(
        doc,
        6,
        "整理环境配置与运行问题，包括 Conda 环境、依赖安装、DeepSeek/百炼 API 配置、Windows UTF-8/GBK 编码问题，为项目演示和后续迭代提供稳定运行入口。",
    )

    add_heading(doc, "专业技能")
    add_bullet(doc, "编程语言：熟悉 Python，了解 Java、C++ 基础语法和面向对象思想，主要项目实践以 Python 为主。")
    add_bullet(doc, "大模型应用：了解 LLM API 调用、Prompt Engineering、工具调用、上下文管理、Token 控制和模型配置流程。")
    add_bullet(doc, "Agent 框架：了解 LangChain、LangGraph 基础用法，能够使用 StructuredTool、StateGraph 编排工具调用、多 Agent 协作和结果校验流程。")
    add_bullet(doc, "RAG 检索：了解文档分块、Embedding、向量库、BM25、混合检索、重排序和引用式回答等基础流程。")
    add_bullet(doc, "工程实践：了解 RESTful API、Git、Conda、Docker 基础使用，具备依赖管理、日志排查、接口联调和基础自动化测试经验。")
    add_bullet(doc, "安全与规范：了解 Agent 工具调用中的权限边界、敏感配置管理、错误处理和服务可用性保障思路。")

    add_heading(doc, "技能证书及其他")
    add_bullet(doc, "语言证书：英语 CET-4、普通话二甲")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    build()
