import { SearchAgentApi, storedToken } from "/assets/api.js";
import { bindConnection } from "/assets/connection.js";
import { bindCorpus } from "/assets/corpus.js";
import { bindCorpusOverview } from "/assets/corpus-list.js";
import { bindMemory } from "/assets/memory.js";
import { bindQuery } from "/assets/query.js";
import { bindSystem } from "/assets/system.js";
import { bindNavigation } from "/assets/ui.js";

const api = new SearchAgentApi(storedToken());

bindNavigation();
bindConnection(api);
bindQuery(api);
const corpusOverview = bindCorpusOverview(api);
bindCorpus(api, corpusOverview.refresh);
bindMemory(api);
bindSystem(api);
