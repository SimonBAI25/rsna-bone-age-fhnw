"""Configure the private RSNA Bone Age project using the signed-in GitHub CLI."""

import json
import re
import subprocess
import sys
from datetime import datetime


OWNER = "SimonBAI25"
REPOSITORY = "rsna-bone-age-fhnw"
PROJECT_NUMBER = 3
ISSUE_NUMBERS = set(range(1, 26))
BOARD_NAME = "Kanban"

STATUSES = {
    "Backlog": ("GRAY", "Planned work"),
    "To Do": ("BLUE", "Ready to start"),
    "In Progress": ("YELLOW", "Work in progress"),
    "Review": ("PURPLE", "Ready for review"),
    "Done": ("GREEN", "Acceptance criteria verified"),
}
PRIORITIES = {
    "P0": ("RED", "Required for submission"),
    "P1": ("YELLOW", "Important for the project"),
    "P2": ("GREEN", "Optional extension"),
}

QUERY = """
query ReadPlanner($owner: String!, $repo: String!, $number: Int!) {
  repository(owner: $owner, name: $repo) {
    id
    issues(first: 50, orderBy: {field: CREATED_AT, direction: ASC}) {
      nodes { id number body labels(first: 20) { nodes { name } } }
    }
  }
  user(login: $owner) {
    projectV2(number: $number) {
      id title url public closed viewerCanUpdate
      repositories(first: 50) { nodes { id } }
      fields(first: 50) {
        nodes {
          ... on ProjectV2FieldCommon { id name dataType }
          ... on ProjectV2SingleSelectField { options { id name description color } }
        }
      }
      items(first: 100) {
        pageInfo { hasNextPage }
        nodes {
          id
          isArchived
          content { ... on Issue { id } }
          status: fieldValueByName(name: "Status") {
            ... on ProjectV2ItemFieldSingleSelectValue { name }
          }
          priority: fieldValueByName(name: "Priority") {
            ... on ProjectV2ItemFieldSingleSelectValue { name }
          }
          due: fieldValueByName(name: "Due date") {
            ... on ProjectV2ItemFieldDateValue { date }
          }
        }
      }
      views(first: 50) { nodes { id name number layout } }
    }
  }
}
"""


def graphql(query, **variables):
    request = json.dumps({"query": query, "variables": variables})
    result = subprocess.run(
        ["gh", "api", "--hostname", "github.com", "graphql", "--input", "-"],
        input=request,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "GitHub CLI request failed")
    response = json.loads(result.stdout)
    if response.get("errors"):
        raise RuntimeError("; ".join(error["message"] for error in response["errors"]))
    return response["data"]


def mutate(operation, inputs, selection):
    input_type = operation[0].upper() + operation[1:] + "Input!"
    for start in range(0, len(inputs), 10):
        batch = inputs[start : start + 10]
        variables = {f"input{i}": value for i, value in enumerate(batch)}
        definitions = ", ".join(f"$input{i}: {input_type}" for i in range(len(batch)))
        calls = "\n".join(
            f"op{i}: {operation}(input: $input{i}) {{ {selection} }}"
            for i in range(len(batch))
        )
        graphql(f"mutation({definitions}) {{ {calls} }}", **variables)


def read_planner():
    data = graphql(QUERY, owner=OWNER, repo=REPOSITORY, number=PROJECT_NUMBER)
    project = (data.get("user") or {}).get("projectV2")
    repository = data.get("repository")
    if not project or not repository:
        raise RuntimeError("Project 3 or the RSNA repository is inaccessible.")
    if project["public"] or project["closed"] or not project["viewerCanUpdate"]:
        raise RuntimeError("Project 3 must be private, open and writable.")
    if not project["title"].startswith("RSNA Bone Age"):
        raise RuntimeError("The title of project 3 does not match the RSNA project.")
    if project["items"]["pageInfo"]["hasNextPage"]:
        raise RuntimeError("Project 3 contains more than 100 items.")
    fields = {field["name"]: field for field in project["fields"]["nodes"]}
    return project, fields, repository


def issue_metadata(repository):
    issues = repository["issues"]["nodes"]
    targets = {}
    for issue in issues:
        if issue["number"] not in ISSUE_NUMBERS:
            continue
        labels = {label["name"] for label in issue["labels"]["nodes"]}
        priority = labels.intersection(PRIORITIES)
        date = re.search(r"\*\*F\u00e4llig\*\* (\d{2}\.\d{2}\.\d{4})", issue["body"])
        if len(priority) != 1 or date is None:
            raise RuntimeError(f"Issue #{issue['number']} needs a priority and due date.")
        targets[issue["id"]] = {
            "number": issue["number"],
            "priority": priority.pop(),
            "due": datetime.strptime(date[1], "%d.%m.%Y").date().isoformat(),
        }
    if {issue["number"] for issue in targets.values()} != ISSUE_NUMBERS:
        raise RuntimeError("The expected issues #1 through #25 were not found.")
    return targets


def options_for(values):
    return [
        {"name": name, "color": color, "description": description}
        for name, (color, description) in values.items()
    ]


def status_key(name):
    return "".join(name.casefold().split())


def configure_fields(project, fields):
    status = fields["Status"]
    existing = {status_key(option["name"]): option for option in status["options"]}
    desired = options_for(STATUSES)
    if set(existing) - {status_key(option["name"]) for option in desired}:
        raise RuntimeError("The project already has custom statuses outside the planned workflow.")
    if [option["name"] for option in status["options"]] != list(STATUSES):
        for option in desired:
            current = existing.get(status_key(option["name"]))
            if current is not None:
                option["id"] = current["id"]
        mutate(
            "updateProjectV2Field",
            [{"fieldId": status["id"], "singleSelectOptions": desired}],
            "projectV2Field { ... on ProjectV2FieldCommon { id } }",
        )

    desired_fields = [
        {"name": "Priority", "dataType": "SINGLE_SELECT", "singleSelectOptions": options_for(PRIORITIES)},
        {"name": "Due date", "dataType": "DATE"},
    ]
    missing = []
    for spec in desired_fields:
        current = fields.get(spec["name"])
        if current is None:
            missing.append({"projectId": project["id"], **spec})
        elif current["dataType"] != spec["dataType"]:
            raise RuntimeError(f"{spec['name']} already exists as a different field type.")
        elif spec["name"] == "Priority" and not PRIORITIES.keys() <= {
            option["name"] for option in current["options"]
        }:
            raise RuntimeError("The existing Priority field needs options P0, P1 and P2.")
    mutate("createProjectV2Field", missing, "projectV2Field { ... on ProjectV2FieldCommon { id } }")


def project_items(project, targets):
    return {
        item["content"]["id"]: item
        for item in project["items"]["nodes"]
        if (item.get("content") or {}).get("id") in targets
    }


def populate_fields(project, fields, targets, added):
    status = {option["name"]: option["id"] for option in fields["Status"]["options"]}
    priority = {option["name"]: option["id"] for option in fields["Priority"]["options"]}
    updates = []
    for issue_id, item in project_items(project, targets).items():
        if item["isArchived"]:
            raise RuntimeError(f"Issue #{targets[issue_id]['number']} is archived in project 3.")
        values = []
        if issue_id in added or not item["status"]:
            values.append(("Status", {"singleSelectOptionId": status["Backlog"]}))
        if not item["priority"]:
            values.append(("Priority", {"singleSelectOptionId": priority[targets[issue_id]["priority"]]}))
        if not item["due"]:
            values.append(("Due date", {"date": targets[issue_id]["due"]}))
        for field_name, value in values:
            updates.append({
                "projectId": project["id"],
                "itemId": item["id"],
                "fieldId": fields[field_name]["id"],
                "value": value,
            })
    mutate("updateProjectV2ItemFieldValue", updates, "projectV2Item { id }")


def configure_board(project, fields, repository):
    if repository["id"] not in {item["id"] for item in project["repositories"]["nodes"]}:
        mutate(
            "linkProjectV2ToRepository",
            [{"projectId": project["id"], "repositoryId": repository["id"]}],
            "repository { id }",
        )
    views = project["views"]["nodes"]
    board = next((view for view in views if view["name"] == BOARD_NAME), None)
    configuration = {
        "visibleFieldIds": [
            fields[name]["id"] for name in ("Title", "Status", "Priority", "Due date", "Milestone")
            if name in fields
        ]
    }
    if board is None:
        mutate(
            "createProjectV2View",
            [{
                "projectId": project["id"],
                "name": BOARD_NAME,
                "layout": "BOARD_LAYOUT",
                "configuration": configuration,
            }],
            "projectV2View { id number layout }",
        )
    elif board["layout"] != "BOARD_LAYOUT":
        mutate(
            "updateProjectV2View",
            [{"viewId": board["id"], "layout": "BOARD_LAYOUT", "configuration": configuration}],
            "projectV2View { id number layout }",
        )


def main():
    project, fields, repository = read_planner()
    targets = issue_metadata(repository)
    configure_fields(project, fields)

    existing = project_items(project, targets)
    added = targets.keys() - existing.keys()
    mutate(
        "addProjectV2ItemById",
        [{"projectId": project["id"], "contentId": issue_id} for issue_id in sorted(added)],
        "item { id }",
    )
    project, fields, repository = read_planner()
    if set(project_items(project, targets)) != set(targets):
        raise RuntimeError("GitHub did not return all 25 linked issues.")

    populate_fields(project, fields, targets, added)
    configure_board(project, fields, repository)

    project, fields, repository = read_planner()
    items = project_items(project, targets)
    if set(items) != set(targets) or any(
        not (item["status"] and item["priority"] and item["due"]) for item in items.values()
    ):
        raise RuntimeError("Some board items are missing or lack fields.")
    if [option["name"] for option in fields["Status"]["options"]] != list(STATUSES):
        raise RuntimeError("The five status options could not be verified.")
    if repository["id"] not in {item["id"] for item in project["repositories"]["nodes"]}:
        raise RuntimeError("The repository link could not be verified.")
    board = next(
        view for view in project["views"]["nodes"]
        if view["name"] == BOARD_NAME and view["layout"] == "BOARD_LAYOUT"
    )
    print(f"KANBAN OK | {len(items)} Issues | Project {PROJECT_NUMBER} private")
    print(f"{project['url']}/views/{board['number']}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, StopIteration) as error:
        sys.exit(f"GitHub Projects: {error}")
