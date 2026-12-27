import { useEffect, useState } from "react";
import { onModelsChanged } from "../lib/modelsChanged";
import { listModels } from "../services/api";

/** The model list, read again after it changes; null until the backend answered. */
export function useModels() {
  const [models, setModels] = useState(null);

  useEffect(() => {
    const read = () =>
      listModels()
        .then((data) => setModels(data.models))
        .catch(() => {});
    read();
    return onModelsChanged(read);
  }, []);

  return models;
}
