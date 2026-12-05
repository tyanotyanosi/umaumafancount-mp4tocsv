"""Tests for ``gui.__main__.main``.

Specification: docs/00-Architecture/gui___main____main.yaml

``main`` sets the CustomTkinter appearance mode and default color
theme, constructs ``MainWindow`` and enters the GUI main loop:

- ``ctk.set_appearance_mode("System")``
- ``ctk.set_default_color_theme("blue")``
- ``app = MainWindow()``; ``app.mainloop()``
- returns ``None`` after ``mainloop()`` returns

Test count: 0 (the spec's ``edge_cases`` list is empty, and the
test-generation rules require a 1-to-1 mapping between edge cases and
test functions). ``main`` is a blocking GUI entry point (it does not
return until the window is closed), so the spec author defined no
executable edge cases; the behavior is documented in the spec only.

``errors`` section of the spec (documented here only, NOT tested, per
the test-generation rules):

- condition: ctk.set_appearance_mode("System")、ctk.set_default_color_theme("blue")、MainWindow()コンストラクタ、app.mainloop()のいずれかが例外を送出する
  behavior: main()では例外を捕捉しないため、呼び出し元へそのまま伝播する
"""
