# -*- coding: utf-8 -*-
"""用本机 MS Word COM 把 docx 转成 PDF(报告提交格式)。
Usage: python -I docx_to_pdf.py <in.docx> [<out.pdf>]
"""
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
import win32com.client  # noqa: E402

src = os.path.abspath(sys.argv[1])
dst = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else src.rsplit(".", 1)[0] + ".pdf"
assert src.endswith(".docx") and os.path.exists(src), src

word = win32com.client.Dispatch("Word.Application")
word.Visible = False
try:
    doc = word.Documents.Open(src, ReadOnly=True)
    doc.SaveAs2(dst, FileFormat=17)  # 17 = wdFormatPDF
    doc.Close(False)
    print("saved", dst, os.path.getsize(dst), "bytes")
finally:
    word.Quit()
