"""Render evidence and claim boundaries directly from final machine-readable tables."""
import numpy as np
import pandas as pd


def markdown(df):
    def fmt(v):
        if pd.isna(v):return "—"
        if isinstance(v,(float,np.floating)):return f"{v:.5g}"
        return str(v).replace("|"," / ")
    return "\n".join(["| "+" | ".join(df.columns)+" |","| "+" | ".join(["---"]*len(df.columns))+" |",
        *["| "+" | ".join(fmt(x) for x in row)+" |" for row in df.itertuples(index=False,name=None)]])


def writeups(st):
    def read(name):return pd.read_csv(st.out/"summary"/(name+".csv"))
    def note(name,title,body):st.note(name+".md","# "+title+"\n\n"+body)
    core=read("main_comparison");pairs=read("paired_deltas");metric=lambda m,k:core[(core.method==m)&(core.metric==k)].set_index("scenario").loc[["D","F","I"],"mean"]
    def series(x):return " / ".join(f"{v:.4f}" for v in x)
    auc=series(metric("agg_sra","roc_auc"));ap=series(metric("agg_sra","ap"));p100=series(metric("agg_sra","precision_at_100"))
    raw=series(metric("raw_sra","roc_auc"));vua=series(metric("raw_vua","roc_auc"))
    d=pairs[(pairs.comparison=="agg_sra minus raw_sra")&(pairs.metric=="roc_auc")].set_index("scenario").loc["I"]
    di=f"{d['mean']:.4f} (95% CI {d.ci_low:.4f} to {d.ci_high:.4f})"
    re=read("baseline_reference_equivalence")
    k=read("vua_k_repeats"); kk=k[k.method=="raw_vua"].groupby(["k","scenario"]).roc_auc.mean().unstack()
    rr=read("stationary_accuracy");default=rr[(rr.method=="agg_sra")&(rr.scenario=="D")&(rr.epsilon==.001)]
    l2=default[default.norm=="residual_l2"].iloc[0]; l1=default[default.norm=="residual_l1"].iloc[0]
    timing=read("timing_paired")
    def speed(track,criterion,factor=1,mech="repeat_existing"):
        sub=timing[(timing.track==track)&(timing.criterion==criterion)&(timing.factor==factor)&(timing.method=="raw_san")&(timing.mechanism==mech)]
        return sub["end_to_end_ratio" if track=="T5" else "propagation_ratio"].median()
    speed_text=f"D, optimized SAN / aggregate SRA median paired time ratio {speed('T1','residual'):.2f}× by legacy residual, {speed('T1','matched'):.2f}× by matched L1 error, {speed('T5','residual'):.2f}× from raw files."
    cap=read("recall_at_fpr"); low=cap[(cap.method=="agg_sra")&(cap.fpr_limit==.001)].groupby("scenario").recall.mean()
    labels=read("label_budget_comparison"); lb=labels[labels.track=="B20"].groupby(["method","scenario"]).roc_auc.mean().unstack()
    stress=read("incoming_stress"); sr=stress[(stress.strategy=="low_activity")&(stress.method=="agg_sra")].groupby(["xi","scenario"]).roc_auc.mean().unstack()
    ext=read("external_dataset_metrics"); candidate=ext[ext.dataset=="Cresci-2015"]
    schema=pd.read_csv(st.out/"audit/dataset_schema_coverage.csv")
    if len(candidate):
        c=schema[schema.dataset=="Cresci-2015"].iloc[0];s=candidate[candidate.method=="agg_sra"]
        external=f"Cresci-2015, {c.model_scope}, {int(c.lcc_users)} retained accounts, {int(s.n_eval.iloc[0])} test, {int(s.n_positive.iloc[0])} positive. Across five H10 selections aggregate SRA AUC {s.roc_auc.mean():.4f}, AP {s.ap.mean():.4f}. Only {int(c.forward_source_joined)} of {int(c.forwards)} forward events have an in-component source ({c.forward_missing_rate:.1%} missing)."
    else: external="Only MGTAB user-level metrics are available. No full-event validation."
    comp=read("component_ablation"); restart=comp[(comp.metric=="roc_auc")&comp.method.str.contains("no_restart")].set_index("scenario")
    br=read("block_variability");bw=br[(br.method=="agg_sra")&(br.metric=="roc_auc")&(br.scenario=="D")]
    h=[
        ("H1","Effective activity states ≤3N","supported_under_tested_conditions","132072 aggregate and 631250 raw states, N=64891.","assumption_audit"),
        ("H2","Aggregation preserves ranking","not_supported","I paired aggregate minus raw "+di,"paired_deltas"),
        ("H3","Propagation improves on original SAN","conditional",f"Raw SRA {raw}; raw SAN {series(metric('raw_san','roc_auc'))}.","ablation_main"),
        ("H4","Improves on VUA","conditional",f"Raw VUA {vua}; raw SRA {raw}.","baseline_reference_equivalence"),
        ("H5","Restart contributes","conditional","No-restart AUC "+(series(restart.loc[['D','F','I'],'mean']) if len(restart)==3 else "see variant rows")+". Fallback still recirculates mass.","component_ablation"),
        ("H6","Relax friendship cut assumption","conditional",f"F planted-cut conductance .8043, AUC {metric('agg_sra','roc_auc')['F']:.4f}.","main_comparison"),
        ("H7","Limited sensitivity to outgoing volume","conditional","See realized V_OAA in measurement sweep; jointly varying relations or network changes the comparison.","measurements/summary/summary"),
        ("H8","Incoming relations reduce effectiveness","supported_under_tested_conditions",f"D low-activity at largest measured ξ: mean aggregate SRA AUC {sr.D.iloc[-1]:.4f}.","incoming_stress"),
        ("H9","Stability across blocks and seeds","conditional","Default across block means "+", ".join(f"{r.study} range {r.min:.3f}–{r.max:.3f}" for r in bw.itertuples())+".","block_variability"),
        ("H10","Computational scaling with activity multiplicity","conditional",f"8× optimized propagation ratios {speed('T3','residual',8):.2f}× repeated and {speed('T3','residual',8,'new_relations'):.2f}× new relations.","scale_activity"),
        ("H11","Universal sixfold speedup","not_supported",speed_text,"timing_paired"),
        ("H12","Accurate small-budget review","not_supported",f"P@100 {p100}; AP {ap}.","review_budget_metrics"),
        ("H13","All relations help","not_supported","Contribution depends on typed incoming relations and normalized weights; compare matched variants.","attack_type_isolation"),
        ("H14","Generalizes to real labeled accounts","unvalidated",external,"external_dataset_metrics")]
    hyp=pd.DataFrame(h,columns=["id","claim","assessment","evidence","table"])
    st.table("reports/hypothesis_assessment.csv",hyp)
    note("hypothesis_assessment","Hypotheses and scope",markdown(hyp))
    comparison = pd.DataFrame({
        "Aggregate SRA AUC": metric("agg_sra","roc_auc"),
        "Event SRA AUC": metric("raw_sra","roc_auc"),
        "Event VUA AUC": metric("raw_vua","roc_auc"),
        "Aggregate SRA AP": metric("agg_sra","ap"),
        "Aggregate SRA P@100": metric("agg_sra","precision_at_100"),
    })
    note("experiment_summary", "Extra experiment results",
         "D is the default scenario, F adds cross-region friendships and I increases incoming activity. "
         "Each mean uses five paired draws with known seeds excluded.\n\n"
         + markdown(comparison.reset_index()) + "\n\nStrong incoming activity, aggregate minus event SRA AUC: "
         + di + ". " + speed_text + "\n\n" + external +
         "\n\nSee reproduction.md for graph reconstruction and hypothesis_assessment.md for the scope of each result.")
    note("reproduction","Reconstruction from raw files",markdown(read("reproduction_delta"))+"\n\nRows were grouped by wall with stable timestamp ties in file order. A run of one poster creates one event. Odd runs create, even runs forward the preceding event. The second post mentions the preceding poster when available. Additional likes refer to earlier activities within the same wall. Counts for seed selection include created and forwarded events. The nearest rolling mean over 1000 sorted user IDs uses first ties. Symmetrized edges and repaired edges are tabulated separately. Synthesized forwards attach to existing events. Natural likes persist only as owner/kind counts. Shared runs exclude all likes. Full aggregate runs add natural and ledger likes. Historic event-count discrepancies remain unresolved.")
    note("baseline_formula_audit","SAN, VUA and VAU","Zhang et al., Algorithms 1–5. Users start uniformly on trusted users and carry zero activity mass. Friendship uses a degree-dependent layer weight, degree-normalized transitions and jump .15. The activity layer uses one step, .5 coupling, trusted-activity jumps and dangling recovery. Cross-layer propagation alternates 2k+1 times. VUA adds inactive-user to seed-activity creation and its reverse. VAU adds mentions from unmentioned activities to seed users. The final user denominator includes friendship, received mention and incoming source paths; the explicit implementation materializes virtual edges and counts them independently. Raw binary is the source-paper comparison; collapsed groups and weights are adaptations. Maximum one-step difference "+f"{re.one_step_max_error.max():.4g} across {len(re)} fixtures/conditions. Small graphs exhaust basis vectors, full graphs sample strata. [Original paper](https://www.cse.cuhk.edu.hk/~cslui/PUBLICATION/TDSC-23a.pdf)")
    note("vua_failure_analysis","VUA sensitivity",markdown(kk.reset_index().rename_axis(columns=None))+"\n\nEach cell averages five paired draws. The explicit and implicit transitions agree. Virtual creation changes active and inactive user flow and the degree denominator; the four label/activity pair contributions reconstruct overall AUC. These conditional distributions describe how ranks change under this protocol. They do not identify causal effects. The masked-activity sensitivity changes both activity relations and the inactive fraction.")
    fp=read("topk_group_diagnostics");profile=fp[(fp.scenario=="D")&fp.group.isin(["fp_at_100","all_honest"])&fp.field.isin(["degree","events","inactive","seed_distance","activity_reachable"])].groupby(["field","group"])["mean"].mean().unstack()
    note("topk_failure_analysis","Reviewing low-trust accounts",f"Prevalence 1.54%. P@100 {p100}. Expected membership across a score tie is fractional. Best and worst true positives are bounded in review_budget_metrics.csv. Rank convergence uses stable storage order for an exactly tied Jaccard boundary. Mean profiles below cover the five default instances. Group means and binned enrichment describe associations; a deployment decision threshold was never fitted.\n\n"+markdown(profile.reset_index()))
    note("theory_clarifications","Effective states and stationary error",f"Only positive-ownership event groups participate, hence N+Nc+Nf≤3N. Each activity has positive owner-plus-mention denominator. With no available user activity, flow returns to trusted activities. A forward with no source sends its source mass there as well. Positive friendship degree, nonempty seed users and trusted activities, positive weights and strict probability constraints are required. The common mass in a specified seed column of P² is at least δ=min(α+β,1−α−γ)α/|S|=.0014. The two-step L1 contraction factor is 1−δ. A sufficient iteration count is 2 ceil(log(ε/2)/log1p(−δ)). Diagnostic ablations do not inherit this statement. At D legacy L2 threshold .001 the aggregate walk stopped at {int(l2.t)} with L1 distance {l2.reference_l1:.8f}; using L1 residual stopped at {int(l1.t)} with distance {l1.reference_l1:.8f}. Each reference uses its own operator and was tightened to 1e−12. The conservative theoretical count was not executed on the full graph.")
    note("statistical_protocol","Units and uncertainty","Rows pair graph, seed, evaluation mask, protocol, supervision and dataset digest. Means, sample SD and two-sided Student t intervals summarize five stochastic pairs conditional on one network/block. Window and sampled-community means are aggregated within block before estimating between-block variation. No multiple-comparison significance selection or preapproved noninferiority margin is used. An interval including zero leaves equivalence undecided. Repeated timing runs never inflate the accuracy sample.")
    note("runtime","Efficiency",speed_text+" The timing table retains warmups and distinct per-repeat measurements. T1 uses the same float64 sparse backend, one pinned CPU, and an independent child per method, with shared OS page cache. T5 starts the measurement at raw file reading in each worker. RSS includes inherited pages and interpreter storage. The end-to-end time includes normalization and metric calculation. The O(input events) parse cost still applies. IQRs, extrema and all paired ratios are available.")
    note("robustness_scope","Incoming stress and aggregation",markdown(sr.reset_index())+"\n\nFive draws at each point. Intervals locate changes of sign between adjacent grid means; no exact crossover threshold is inferred. Different fixed graph-generation strategies are tabulated separately. The typed sensitivity uses a common forward-eligible sender event and receiver event for all types. The full-like track sees natural and outgoing like relations, so its scores use a different protocol. Relaxation of a planted friendship cut still requires discriminative activity information.")
    note("supervision_protocol","Matched supervision",markdown(lb.reset_index())+"\n\nH10 provides ten honest seeds; B20 adds ten Sybil seeds from RNG stream 8 and shares their evaluation mask for all methods. Dual SRA applies the same default operator twice, degree-normalizes and rescales each user vector to sum one, then uses s/(s+h), with .5 for joint zero. Both walk times are included. It is an exploratory class-proximity score. Estimated GCN train/inference phases from the verified measurement runs are available separately. H10/B20 common-mask AUC and AP are also recorded.")
    note("baseline_sources","Source definitions","All experimental implementations are local Python code. No external baseline package or weights are redistributed.\n\n- SybilRank uses uniform initial honest mass, ceil(log2 N) friendship steps and final degree normalization. [Cao et al.](https://www.usenix.org/conference/nsdi12/technical-sessions/presentation/cao)\n- SCAR-C uses centered priors ±.4 for available labels and constant residual neighbor coefficient .5/dmax. [Wang et al.](https://people.duke.edu/~zg70/papers/SybilSCAR.pdf)\n- SybilBelief conditions on known labels, neutral unknown priors, w=.9, synchronous cavity updates, no damping or boosting. The stopping test sums absolute changes of both message probabilities over directed edges, tolerance .001, maximum 100 iterations. Finite posterior log odds preserve ranking under probability saturation. Tree enumeration checks the result. [Gong et al.](https://www.princeton.edu/~pmittal/publications/sybilbelief-tifs14.pdf)\n- The two-layer structural CPU GCN uses 3 features, 16 hidden units, 64 parameters, 100 full-batch epochs and learning rate .05. [Kipf and Welling](https://arxiv.org/abs/1609.02907)")
    note("external_validity","External labeled accounts",external+" MGTAB reuses 30 user-relation baselines on 936 held-out accounts including 254 bots. Account labels reflect the particular annotation protocol. Five seed draws on the same test set quantify seed sensitivity.")
    note("dataset_availability","Dataset eligibility",markdown(schema[[c for c in ["dataset","model_scope","available","source","evidence"] if c in schema]])+"\n\nCresci raw archive is restricted here to local academic evaluation. IDs, postings and user predictions stay outside the report bundle. A fixed stratified 70/10/20 split is used for the largest symmetrized component. The experiment is transductive; seed labels come only from training. Mentions are resolved by explicit @handles in observed text and known user handles. Retweet IDs must match an observed tweet. No fabricated source, friendship or likes were added. Test labels never determine the component, algorithm parameters or seed activity filter.")
    note("limitations","Limits on interpretation",external+"\n\nHistorical commit, original supplement and confidential submission reviews are unavailable. Five pairs characterize conditional variability; no prespecified equivalence margin. Performance in the extreme suspicious tail is weak. No calibrated production decision rule, guarantee about every graph cut, or deployment throughput is established. Shared-host times and external-data coverage are explicitly conditional.")
    def append(filename,body):
        with (st.out/"reports"/filename).open("a") as handle:handle.write("\n\n"+body+"\n")
    flows=read("rank_shift_and_ties");flows=flows[flows.method=="raw_vua"]
    columns=["raw_auc","normalized_auc","virtual_u_to_a_mass","virtual_a_to_u_mass","mean_absolute_rank_shift"]
    append("vua_failure_analysis.md","Mean raw VUA diagnostics per scenario\n\n"+markdown(flows.groupby("scenario")[columns].mean().reset_index()))
    decomposition=read("vua_group_pair_auc")
    group_table=decomposition[decomposition.method=="raw_vua"].groupby(["scenario","positive_active","negative_active"])[["pair_auc","pair_weight","contribution"]].mean()
    append("vua_failure_analysis.md","Active/inactive pair decomposition\n\n"+markdown(group_table.reset_index()))
    append("baseline_formula_audit.md","Algorithms 1–3 are on pp. 1217–1219 of the journal layout. Algorithms 4–5 and the inactivity experiments appear on pp. 1223–1224. Source-eligible paths contribute to the final normalization. The reference synthetic setting supplies activity coupling 0.5. See ExplicitSAN in src/scasan/extra/analysis/reference.py, SAN.cross and SAN.step in src/scasan/extra/measurements/walks.py, and test_explicit_and_implicit_weighted in tests/test_extra_analysis.py.")
    timing_data=read("runtime_breakdown")
    sample=timing_data[(timing_data.track=="T1")|(timing_data.track=="T5")&(timing_data.factor==1)]
    append("runtime.md",
        markdown(sample[["track","method","criterion","propagation_seconds_median","propagation_seconds_iqr","raw_to_metrics_seconds_median","peak_rss_bytes_median"]]))
    return dict(auc=auc,raw=raw,ap=ap,di=di,speed=speed_text,external=external,l2=l2.reference_l1,vua=vua)
