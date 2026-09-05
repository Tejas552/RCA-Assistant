"""
RCA Assistant -- main entry point.

Run this instead of remembering which of the five scripts to call.

    python main.py

Presents a menu to build the knowledge base, run the interactive chatbot,
run a one-shot query, run trend analysis, or get the command to launch the
web app (Streamlit apps must be launched via the `streamlit` command, not
plain `python`, so this prints the exact command rather than running it).
"""
import sys

MENU = """
=== RCA Assistant ===

1. Build / rebuild the knowledge base   (rca_ingest.py)
2. Interactive chatbot (terminal)       (rca_chat.py)
3. One-shot root cause query            (rca_query.py)
4. Trend analysis across all records    (rca_trends.py)
5. Show command to launch the web app   (rca_webapp.py via Streamlit)
0. Exit
"""


def main():
    while True:
        print(MENU)
        choice = input("Choose an option: ").strip()

        if choice == "1":
            import rca_ingest
            rca_ingest.main()
        elif choice == "2":
            import rca_chat
            rca_chat.main()
        elif choice == "3":
            import rca_query
            suggestion, sources = rca_query.suggest_root_cause(
                input("Enter the new deviation description: ").strip()
            )
            print("\n=== SUGGESTED ROOT CAUSE ANALYSIS ===\n")
            print(suggestion)
        elif choice == "4":
            import rca_trends
            rca_trends.main()
        elif choice == "5":
            print(
                "\nStreamlit apps are launched with the `streamlit` command, "
                "not `python`. Run this from the src/ folder:\n\n"
                "    streamlit run rca_webapp.py --server.address 0.0.0.0 --server.port 8501\n"
            )
        elif choice == "0":
            print("Goodbye.")
            sys.exit(0)
        else:
            print("Not a valid option, try again.")


if __name__ == "__main__":
    main()
