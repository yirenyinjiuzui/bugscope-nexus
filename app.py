"""Bilingual UI for the local review workflow."""
import json
import os
from pathlib import Path

import requests
import streamlit as st

BASE = "http://127.0.0.1:" + str(int(os.getenv("BUGSCOPE_PORT", "8000")))
SAMPLES = json.loads(Path(__file__).with_name('examples.json').read_text(encoding='utf-8'))
st.set_page_config(page_title="BugScope Nexus", layout="wide", initial_sidebar_state="collapsed")


def call(endpoint, data=None):
    try:
        with requests.Session() as client:
            client.trust_env = False
            response = client.request('GET' if data is None else 'POST',
                                      BASE + '/api/' + endpoint, json=data, timeout=90)
            response.raise_for_status()
            return response.content if endpoint == 'history/export' else response.json()
    except requests.RequestException:
        st.error(t("Start the local API with python main.py, then refresh this page.",
                   "请运行 python main.py 启动本地接口，再刷新页面。"))
        st.stop()


st.markdown("""<style>
.block-container{max-width:1150px;padding-top:3.3rem;padding-bottom:2rem}
.hero{background:#102944;color:#fff;border-radius:14px;padding:22px 30px;margin-bottom:8px}
.hero strong{display:block;font:700 34px/1.3 "Segoe UI",sans-serif;letter-spacing:-1px}
.hero div{color:#abeee0;font:600 13px/1.4 Consolas,monospace;letter-spacing:2px;margin-bottom:6px}
.hero span{display:block;margin-top:6px;font:16px/1.5 "Segoe UI",sans-serif;color:#d4e0ec}
[data-testid="stMetricValue"]{font-size:1.65rem}
[data-testid="stCaptionContainer"] p{color:#53677b}
textarea{font-family:Consolas,monospace!important;font-size:14px!important}
</style>""", unsafe_allow_html=True)
language = st.segmented_control("Language", ["English", "中文"], default="English",
                                label_visibility="collapsed", key="language")
def t(en, zh):
    return zh if language == '中文' else en


st.markdown('<div class="hero"><div>JAVA  /  COMMIT REVIEW</div><strong>BugScope Nexus</strong><span>'
            + t("Inspect a change, review the model output and keep a local audit trail.",
                "查看一次代码变更，核对模型输出，把审查结果保存在本机。")
            + '</span></div>', unsafe_allow_html=True)
review, history, study = st.tabs([t("Review", "代码审查"), t("Saved reviews", "审查记录"),
                                  t("JDT experiment", "JDT 实验")])
with review:
    left, right = st.columns([1.3, 1], gap="large")
    with left:
        sample = st.selectbox(t("Example", "虚构示例"), range(len(SAMPLES)),
                              format_func=lambda i: SAMPLES[i]['title'], key='sample')
        example = SAMPLES[sample]
        message = st.text_input(t("Commit message", "提交说明"), example["commit_message"],
                                key=f"msg-{sample}", max_chars=500)
        diff = st.text_area(t("Java diff", "Java 代码差异"), example["code_diff"],
                            key=f"diff-{sample}", height=217, max_chars=50000)
        data = {"commit_message": message, "code_diff": diff}
        ready = bool(message.strip() and diff.strip())
        if not ready:
            st.info(t("Enter a message and a diff.", "请填写提交说明和变更内容。"))
        st.caption(t("Only the local API receives your input.", "输入仅发送给本机接口。"))
    with right:
        if ready:
            result = call('predict', data)
            values = result['metrics']
            with st.container(border=True):
                source = result['source']
                if source == 'recorded':
                    st.caption(t('RECORDED OUTPUT  /  FICTIONAL CHANGE', '已记录输出  /  虚构提交'))
                elif source == 'live':
                    st.caption(t('LOCAL INFERENCE', '本机实时推理'))
                else:
                    st.caption(t('INPUT FEATURES ONLY', '仅显示输入特征'))
                if result['score'] is not None:
                    st.metric(t('Raw model score', '模型原始分数'), f"{result['score']:.6f}")
                    st.caption(t('A ranking signal. This score is not calibrated.',
                                 '该分数用于排序，未经概率校准。'))
                else:
                    st.info(t('This edit has no recorded result. Load local weights for a new score.',
                              '这次编辑没有对应的历史结果。请加载本地模型重新评分。'))
                st.divider()
                first, second = st.columns(2)
                first.metric(t('Added lines', '新增行'), values['added'])
                second.metric(t('Deleted lines', '删除行'), values['deleted'])
                first.metric(t('Files', '文件数'), values['files'])
                second.metric(t('Fix keyword', '修复关键词'),
                              t('Yes', '是') if values['fix'] else t('No', '否'))
            if st.button(t('Save review', '保存审查记录'), type='primary',
                         disabled=result['score'] is None, width='stretch'):
                call('history/add', data)
                st.success(t("Saved to local history.", "已保存至本机历史记录。"))
            st.caption(t('The web model uses these four inputs and ten fixed defaults alongside the commit text.',
                         '网页模型使用提交文本、上面四项输入和十项固定默认值。'))

with history:
    st.subheader(t('Local review history', '本机审查记录'))
    st.caption(t("The database stores a sample title, score, source and time. It omits the message and diff.",
                 "数据库只记录示例标题、分数、来源和时间，不保存提交说明和代码。"))
    rows = call('history/all')
    if rows:
        st.dataframe(rows, hide_index=True, width='stretch')
        st.download_button(t("Download CSV", "导出 CSV"), call("history/export"), "reviews.csv",
                           "text/csv")
    else:
        st.info(t("Save a scored example to see it here.", "保存一条带分数的审查记录后即可在此查看。"))

with study:
    st.subheader(t('A separate offline experiment', '独立的离线实验'))
    st.write(t('Three runs on 656 JDT commits. The top 164 averaged about 118 defect labels. A random sample of 164 would average 83.',
               '三轮实验使用同一组 656 条 JDT 提交。排名前 164 的提交平均约有 118 条带缺陷标签。随机选取 164 条，期望值为 83 条。'))
    st.image(str(Path(__file__).with_name('result.svg')), width='stretch')
    st.caption(t('The offline model uses cross-attention and 14 measured features. The web demo uses another checkpoint.',
                 '离线模型使用交叉注意力和 14 项实测特征，网页演示使用另一份模型权重。'))

