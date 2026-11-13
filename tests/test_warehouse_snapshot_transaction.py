from quant.data.warehouse import commit_snapshot_transaction


class ModernConnection:
    def __init__(self):
        self.commits = 0

    def commit(self):
        self.commits += 1


class LegacyConnection:
    def __init__(self):
        self.statements = []

    def exec_driver_sql(self, statement):
        self.statements.append(statement)


def test_modern_sqlalchemy_connection_uses_commit_method():
    connection = ModernConnection()
    commit_snapshot_transaction(connection)
    assert connection.commits == 1


def test_legacy_sqlalchemy_connection_commits_through_driver_sql():
    connection = LegacyConnection()
    commit_snapshot_transaction(connection)
    assert connection.statements == ["COMMIT"]
