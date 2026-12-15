from langchain_core.runnables import RunnableLambda

from engine.search import Hit


def ev(action, when, text="", title=None, author="u0", comment_id=None):
    return {"action": action, "author": author, "comment_id": comment_id, "datetime": when,
            "masked_author": "u0", "text": text, "title": title,
            "type": "comment" if action == "created" else "issue"}


def unit(i, dim=384):
    v = [0.0] * dim
    v[i] = 1.0
    return v


def vec_literal(v):
    return "[" + ",".join(map(str, v)) + "]"



def hit(n):
    return Hit(n, "pytorch/pytorch", n, f"title {n}", "closed", 1.0, None, None)


def issue_url(n):
    return f"https://github.com/pytorch/pytorch/issues/{n}"


def add_issue(conn, issue_id, title, body="", embedding=None, repo="pytorch/pytorch", state="closed", refresh=True,
              author="u0", closed_by=None, closed_at=None):
    conn.execute("INSERT INTO issues (issue_id, repo, number, title, body, state, created_at, updated_at, source, "
                 "author, closed_by, closed_at) VALUES (%s, %s, %s, %s, %s, %s, now(), now(), 'stack', %s, %s, %s)",
                 (issue_id, repo, issue_id, title, body, state, author, closed_by, closed_at))
    if embedding is not None:
        conn.execute("INSERT INTO issue_embeddings (issue_id, model, embedding) VALUES (%s, 'test', %s::vector)",
                     (issue_id, vec_literal(embedding)))
    if refresh:  # keyword search reads per-word counts from this view; db/transform_issues.sql refreshes it in production
        conn.execute("REFRESH MATERIALIZED VIEW lexeme_stats")


def add_comment(conn, issue_id, comment_id, author, body, when):
    conn.execute("INSERT INTO issue_comments (comment_id, issue_id, author, created_at, body) VALUES (%s, %s, %s, %s, %s)",
                 (comment_id, issue_id, author, when, body))


class FakeChat:
    """Stands in for ChatGoogleGenerativeAI, so no test touches the network. Replies from a script and records every
    call. An Exception in a script is raised instead of returned."""
    def __init__(self, replies=(), picks=()):
        self.replies, self.picks = list(replies), list(picks)
        self.tool_choices, self.seen, self.schemas = [], [], []

    def _next(self, script, messages):
        self.seen.append(messages)
        reply = script.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def bind_tools(self, tools, tool_choice=None, **kwargs):
        self.tool_choices.append(tool_choice)
        return RunnableLambda(lambda messages: self._next(self.replies, messages))

    def with_structured_output(self, schema, **kwargs):
        self.schemas.append(schema)
        return RunnableLambda(lambda messages: schema(picks=self._next(self.picks, messages)))
