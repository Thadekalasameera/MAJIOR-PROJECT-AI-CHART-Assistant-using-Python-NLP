"""
chatbot_gui.py
================
Tkinter desktop interface for the AI Chat Assistant.

Objective
---------
Provide a simple chat-style desktop window where the user types a
message, presses Send (or Enter), and sees the bot's reply appear in
a scrolling conversation log — similar to a basic messaging app.

This file only handles the UI. All NLP/intent logic lives in
chatbot_core.py (ChatbotEngine), keeping the interface and the "brain"
of the bot cleanly separated.
"""

import os
import tkinter as tk
from tkinter import ttk, scrolledtext

from chatbot_core import ChatbotEngine


INTENTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "intents.json")


class ChatbotApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("AI Chat Assistant")
        self.geometry("520x640")
        self.minsize(420, 480)

        self.engine = ChatbotEngine(INTENTS_PATH)

        self._build_ui()
        self._show_welcome_message()

    # ---- UI construction --------------------------------------------
    def _build_ui(self):
        pad = {"padx": 10, "pady": 6}

        title = ttk.Label(self, text="🤖 AI Chat Assistant", font=("Segoe UI", 16, "bold"))
        title.pack(anchor="w", **pad)

        subtitle = ttk.Label(
            self, text="Type a message below and press Enter or click Send.",
            font=("Segoe UI", 9)
        )
        subtitle.pack(anchor="w", padx=10)

        # --- Chat log (scrollable, read-only) ---
        chat_frame = ttk.Frame(self)
        chat_frame.pack(fill="both", expand=True, padx=10, pady=8)

        self.chat_log = scrolledtext.ScrolledText(
            chat_frame, wrap="word", state="disabled",
            font=("Segoe UI", 10), bg="#f5f5f5"
        )
        self.chat_log.pack(fill="both", expand=True)

        # Text tags for styling user vs bot messages
        self.chat_log.tag_config("user", foreground="#1a5fb4", justify="right",
                                  font=("Segoe UI", 10, "bold"))
        self.chat_log.tag_config("bot", foreground="#26a269", justify="left",
                                  font=("Segoe UI", 10, "bold"))
        self.chat_log.tag_config("bot_msg", foreground="#111111", justify="left")
        self.chat_log.tag_config("user_msg", foreground="#111111", justify="right")
        self.chat_log.tag_config("meta", foreground="#888888", font=("Segoe UI", 8))

        # --- Input row ---
        input_frame = ttk.Frame(self)
        input_frame.pack(fill="x", padx=10, pady=(0, 10))

        self.input_var = tk.StringVar()
        self.input_entry = ttk.Entry(input_frame, textvariable=self.input_var, font=("Segoe UI", 11))
        self.input_entry.pack(side="left", fill="x", expand=True, ipady=6)
        self.input_entry.bind("<Return>", lambda event: self._on_send())
        self.input_entry.focus_set()

        self.send_btn = ttk.Button(input_frame, text="Send", command=self._on_send)
        self.send_btn.pack(side="left", padx=(6, 0))

        # --- Bottom controls ---
        controls_frame = ttk.Frame(self)
        controls_frame.pack(fill="x", padx=10, pady=(0, 10))

        self.debug_var = tk.BooleanVar(value=False)
        debug_check = ttk.Checkbutton(
            controls_frame, text="Show matched intent & confidence (debug)",
            variable=self.debug_var
        )
        debug_check.pack(side="left")

        clear_btn = ttk.Button(controls_frame, text="Clear chat", command=self._on_clear)
        clear_btn.pack(side="right")

    # ---- chat logic -------------------------------------------------
    def _show_welcome_message(self):
        self._append_message(
            "bot",
            "Hi! I'm your AI Chat Assistant. Ask me things like "
            "\"what is python\", \"tell me a joke\", or \"what time is it\"."
        )

    def _on_send(self):
        text = self.input_var.get().strip()
        if not text:
            return

        self._append_message("user", text)
        self.input_var.set("")

        response, tag, confidence = self.engine.get_response(text)
        self._append_message("bot", response, tag=tag, confidence=confidence)

        # Exit gracefully if user says goodbye-type message
        if tag == "goodbye":
            self.after(1200, self._show_goodbye_and_lock)

    def _show_goodbye_and_lock(self):
        self.input_entry.config(state="disabled")
        self.send_btn.config(state="disabled")

    def _append_message(self, sender, text, tag=None, confidence=None):
        self.chat_log.config(state="normal")

        if sender == "user":
            self.chat_log.insert("end", "You\n", "user")
            self.chat_log.insert("end", f"{text}\n\n", "user_msg")
        else:
            self.chat_log.insert("end", "Bot\n", "bot")
            self.chat_log.insert("end", f"{text}\n", "bot_msg")
            if self.debug_var.get() and tag is not None:
                self.chat_log.insert(
                    "end", f"[intent: {tag} | confidence: {confidence:.2f}]\n", "meta"
                )
            self.chat_log.insert("end", "\n")

        self.chat_log.config(state="disabled")
        self.chat_log.see("end")

    def _on_clear(self):
        self.chat_log.config(state="normal")
        self.chat_log.delete("1.0", "end")
        self.chat_log.config(state="disabled")
        self._show_welcome_message()


if __name__ == "__main__":
    app = ChatbotApp()
    app.mainloop()
