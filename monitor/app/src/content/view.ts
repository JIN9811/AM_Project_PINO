import { createDataView } from "./shared/DataView";

// Shape inferred from the supplied rows. Review changes when adding queries/columns.
// This declares fields, not metric meaning or an aggregation rule.
// Empty datasets cannot infer measure types: declare their reviewed fields before adding components.
export const View = createDataView({
  "progress": {
    "columns": {
      "phase": "string",
      "status": "string"
    },
    "breakdown": [
      "phase",
      "status"
    ]
  }
});
export type RowsOf<K extends Parameters<typeof View.useQuery>[0]> = ReturnType<typeof View.useQuery<K>>["rows"];
