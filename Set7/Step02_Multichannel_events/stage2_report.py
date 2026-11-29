"""Figures and atomic Step 3 publication for the channel-based sorting pipeline."""
import os
import csv
from collections import Counter
from pathlib import Path
from shutil import copytree, rmtree
from tempfile import TemporaryDirectory
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
from matplotlib.font_manager import FontProperties

# Same type hierarchy as Stage 1 (Matplotlib's default sans-serif family).
plt.rcParams.update({
    "font.family": "DejaVu Sans", "figure.titlesize": 18, "figure.titleweight": "bold",
    "figure.labelsize": 12, "axes.titlesize": 14, "axes.titleweight": "normal",
    "axes.labelsize": 12, "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
})


def publish_step3_input(snapshot, result):
    """Keep this run's own waveforms while publishing a complete copy to Step 3."""
    with TemporaryDirectory(prefix=".publish-", dir=snapshot.parent) as temp:
        staged = Path(temp) / "Step3_Input"
        copytree(snapshot, staged)
        _swap_step3_input(staged, result)


def _swap_step3_input(staged, result):
    result = result.resolve()
    target = result / "Step3_Input"
    previous = result / ".Step3_Input.previous"
    with (result / ".Step3_Input.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        # Recover an interrupted swap before replacing its output.
        if previous.exists():
            if not target.exists():
                previous.rename(target)
            elif previous.resolve().parent == result:
                rmtree(previous)
        if target.exists():
            target.rename(previous)
        try:
            staged.rename(target)
        except OSError:
            if previous.exists():
                previous.rename(target)
            raise
        if previous.exists() and previous.resolve().parent == result:
            rmtree(previous)


def event_signature_figure(root):
    """Illustrate the multichannel signature and the NEO times that formed one event."""
    folder = root/"Event_Waveforms"
    examples, counts = {}, Counter()
    rng = np.random.default_rng(7)
    with (folder/"events.csv").open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            if int(row["n_neo"]) < 2:
                continue
            key = row["decision_evidence"]
            counts[key] += 1
            if rng.integers(counts[key]) == 0:
                examples[key] = row
    if not examples:
        return
    hits = {r["event_id"]: {} for r in examples.values()}
    with (root/"event_attribution.csv").open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["event_id"] in hits:
                hits[row["event_id"]][int(row["channel"])] = int(row["neo_sample"])
    fig, axes = plt.subplots(1, len(examples), figsize=(6*len(examples), 5), squeeze=False,
                             constrained_layout=True)
    for ax, (key, row) in zip(axes.flat, sorted(examples.items())):
        ch, j = int(row["owner_ch"]), int(row["npz_event_row"])
        with np.load(folder/f"CH{ch}.npz", allow_pickle=False) as z:
            a, b = z["contact_indptr"][j:j+2]
            xy = z["coordinates_um"][a:b]
            order = np.lexsort((xy[:,0], xy[:,1]))
            channels = z["channel"][a:b][order]
            waves = z["waveforms_uV"][a:b][order]
            offsets, fs = z["offsets_samples"], int(z["fs"].item())
        step = max(1., 2.1*np.nanmax(np.abs(waves)))
        for k, (c, wave) in enumerate(zip(channels, waves)):
            y = wave - k*step
            ax.plot(offsets*1000/fs, y, color="#b45838" if c == ch else "#246582")
            t = hits[row["event_id"]].get(c)
            if t is not None:
                sample = t-int(row["anchor_sample"])
                if offsets[0] <= sample <= offsets[-1]:
                    ax.plot(sample*1000/fs, y[sample-offsets[0]], "ko", ms=4)
        title = "Strong mode" if key == "strong_mode" else "Weak voltage path"
        ax.axvline(0, color=".55", ls="--", lw=1)
        ax.set(title=f"{title} | {row['event_id']} | {row['n_neo']} detections",
               yticks=-step*np.arange(len(channels)), yticklabels=[f"CH{c}" for c in channels],
               ylabel=f"Baseline spacing ({step:.0f} µV)", xlabel="Time from common event anchor (ms)")
    save_panel(fig, root/"Main_Figures", "multichannel_event_signatures",
               "One representative per event | dots mark member NEO triggers")


def association_figure(root, channels, folder):
    index = {c:i for i,c in enumerate(channels)}
    matrix = np.full((len(channels),len(channels)),np.nan)
    owners = {}
    group_sizes = Counter()
    with (root/"event_attribution.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = int(row["channel"]),int(row["stage1_event_row"])
            owner = int(row["owner_ch"]),int(row["owner_row"])
            owners[key] = owner
            group_sizes[owner] += 1
    decisions = Counter()
    with (root/"neighbor_pairs.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            a,b = int(row["ch_a"]),int(row["ch_b"])
            i,j = index[a],index[b]
            if np.isnan(matrix[i,j]):
                matrix[i,j] = matrix[j,i] = 0
            status = row["status"]
            if status=="linked":
                same = owners[a,int(row["row_a"])]==owners[b,int(row["row_b"])]
                status = "same owner" if same else "competing groups"
                if same:
                    matrix[i,j] += 1
                    matrix[j,i] += 1
            decisions[status] += 1
    fig,axes = plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
    size,count = np.unique(list(group_sizes.values()),return_counts=True)
    axes[0].bar(size,count,color="#216da1")
    axes[0].set(xlabel="NEO detections per group",ylabel="Event groups")
    keys = ["same owner","competing groups","review_waveform","ambiguous_time"]
    bars = axes[1].barh(range(4),[decisions[k] for k in keys],color="#7695ab")
    axes[1].set(yticks=range(4),yticklabels=["Common owner","Competing groups","Waveform review","Time ambiguity"],
                xlabel="Neighbor detection pairs")
    axes[1].bar_label(bars,fmt="%d",fontsize=10)
    axes[1].margins(x=.24)
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#dddddd")
    mesh = axes[2].imshow(matrix,origin="lower",cmap=cmap,vmin=0)
    ticks = np.arange(0,len(channels),8)
    axes[2].set(xticks=ticks,yticks=ticks,xticklabels=np.asarray(channels)[ticks],
                yticklabels=np.asarray(channels)[ticks],xlabel="Channel",ylabel="Channel")
    fig.colorbar(mesh,ax=axes[2],label="Linked pairs with common owner")
    fig.suptitle("Spatial ownership of neighboring NEO detections")
    fig.savefig(folder/"10_array_neighbor_association.png",dpi=190,bbox_inches="tight")
    plt.close(fig)


def landmark_waveforms(root,ch,trace,neo,fs,prefix,landmarks):
    folder=root/"QC_Figures"
    radius=round(.0005*fs)
    offsets=np.arange(-radius,round(.0015*fs)+1)
    # Common boundary-safe denominator even for references at either search limit.
    safe=(neo+offsets[0]-radius>=0)&(neo+offsets[-1]+radius<len(trace))
    neo=neo[safe]
    trough,peak,center,cross,rising=landmarks(trace,neo,fs,include_slope=True)
    names=["NEO peak","Largest positive peak","Deepest negative trough","Curvature-weighted center",
           "First rising zero crossing","Maximum rising slope"]
    refs=[neo,peak,trough,center,cross,rising]
    paired=np.flatnonzero(np.all(np.asarray(refs)>=0,axis=0))
    shown=np.random.default_rng(7+ch).choice(paired,min(200,len(paired)),replace=False)
    panels=[(ref,shown,name) for ref,name in zip(refs,names)]
    fig,axes=plt.subplots(2,3,figsize=(14,7),sharex=True,sharey=True,constrained_layout=True)
    title=f"CH{ch} | Same {len(shown)} of {len(paired):,} paired events"
    for ax,(ref,ix,label) in zip(axes.flat,panels):
        ax.plot(offsets*1000/fs,trace[ref[ix,None]+offsets].T,color="#216da1",alpha=.22,lw=1)
        ax.axvline(0,color="#b64a23",ls="--",lw=.85)
        ax.set_xlim(offsets[[0,-1]]*1000/fs)
        ax.set_title(label)
    fig.supxlabel("Time from landmark (ms)")
    fig.supylabel("Filtered voltage (µV)")
    save_panel(fig,folder,prefix,title)
    values=[]
    for k,ref in enumerate(refs):
        iq=np.nan
        if len(paired):
            clips=trace[ref[paired,None]+offsets]
            iq=np.median(np.diff(np.percentile(clips,[25,75],axis=0),axis=0))
        hit=100*np.mean(abs(ref[paired]-neo[paired])==radius) if k and len(paired) else np.nan
        values.append([100*np.mean(ref>=0) if len(neo) else np.nan,iq,hit])
    with (folder/"02_landmark_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["method","eligible_neo_events","paired_events","coverage_pct","median_timepoint_IQR_uV","boundary_pct"])
        writer.writerows((name,len(neo),len(paired),*row) for name,row in zip(names,values))
    fig,axes=plt.subplots(1,3,figsize=(15,4.6),sharey=True,constrained_layout=True)
    for ax,vals,label in zip(axes,np.array(values).T,["Landmark coverage (%)","Median waveform IQR (µV)","Search boundary hits (%)"]):
        ax.set(yticks=range(len(names)),yticklabels=names,title=label)
        ax.grid(axis="y",alpha=.16)
        for i,val in enumerate(vals):
            if np.isfinite(val):
                ax.scatter(val,i,color="#b64a23" if names[i]=="Deepest negative trough" else "#216da1")
                ax.annotate(f"{val:.2f}",(val,i),xytext=(6,0),textcoords="offset points",va="center")
            else:
                ax.text(.03,i,"n/a",transform=ax.get_yaxis_transform(),va="center")
        ax.margins(x=.24,y=.09)
    axes[0].invert_yaxis()
    save_panel(fig,folder,"02b_landmark_metrics",f"CH{ch} | Landmark coverage and paired alignment metrics")


def write_figures(root,handoff,channels,summary,comparison,methods,best,*,proto=False):
    folder = root/"Main_Figures"
    folder.mkdir(exist_ok=True)
    if not proto:
        association_figure(root,channels,root/"QC_Figures")
    qc = np.array(summary,dtype=float)
    fig,(ax,bx) = plt.subplots(2,1,figsize=(12,6),sharex=True,constrained_layout=True)
    for i,label in ((1,"NEO detections"),(2,"Channel owners"),(5,"Exported to PCA")):
        ax.plot(channels,qc[:,i],".-",label=label,alpha=.8)
    ax.set(ylabel="Events",title="Local event grouping and alignment yield")
    ax.legend(frameon=False)
    owners, exported = qc[:,2], qc[:,5]
    for i,label,denominator in ((3,"Missing landmark",owners),(4,"Recording edge",owners),
                                (6,"Fit at search limit",exported)):
        rate = np.divide(100*qc[:,i],denominator,out=np.full(len(qc),np.nan),where=denominator>0)
        bx.plot(channels,rate,".",label=label)
    bx.set(xlabel="Owner channel",ylabel="Events (%)")
    bx.legend(frameon=False)
    fig.savefig(root/"QC_Figures"/"09_array_channel_qc.png",dpi=220,bbox_inches="tight")
    plt.close(fig)

    trough_comparison(folder,comparison)

    example_channels = [c for c in (44,55,64) if c in channels]
    for ch in example_channels:
        pca_detail(folder if ch==44 else root/"QC_Figures",handoff,ch)
    fit_figures(folder,root,handoff,example_channels)

    cols=8
    gridrows=(max(channels)+cols-1)//cols
    fig,axes=plt.subplots(gridrows,cols,figsize=(19,gridrows*2.0),squeeze=False,constrained_layout=True)
    for ch,ax in enumerate(axes.flat,start=1):
        if ch not in channels:
            ax.axis("off")
            continue
        with np.load(handoff/f"CH{ch}_pooled.npz") as z:
            scores=z["scores"][:,:2]
            good=np.flatnonzero(np.isfinite(scores).all(axis=1))
            shown=np.random.default_rng(7+ch).choice(good,min(400,len(good)),replace=False)
            ax.scatter(*scores[shown].T,s=4,alpha=.55,color="#216da1",linewidths=0)
            ax.set_title(f"CH{ch} | {len(shown)}/{len(scores)}",fontsize=10)
            ax.tick_params(labelsize=10)
    fig.supxlabel("PC1")
    fig.supylabel("PC2")
    save_panel(fig,root/"QC_Figures","07b_all_channel_PCA","Per-channel waveform PCA | displayed / exported events")

def save_panel(fig,folder,name,title):
    fig.suptitle("Set 7 | Stage 2 | "+title,fontweight="bold")
    fig.savefig(folder/(name+".png"),dpi=220,bbox_inches="tight")
    plt.close(fig)


def draw_workflow(stages, path):
    fig, ax = plt.subplots(figsize=(6.8, 1.0 + .82*len(stages)), constrained_layout=True)
    # Size every box from the widest rendered line. Layout dimensions are in points.
    renderer = fig.canvas.get_renderer()
    widths = [renderer.get_text_width_height_descent(line, font, False)[0]
              for name, detail in stages
              for line, font in ((name, FontProperties(size=14, weight="bold")),
                                 (detail, FontProperties(size=11)))]
    width = max(widths) * 72 / fig.dpi + 20
    height, gap = 42, 15
    pitch = height + gap
    ax.set(xlim=(-10, width + 10), ylim=(-height / 2 - 5, (len(stages)-1)*pitch + height/2 + 5),
           aspect="equal")
    ax.axis("off")
    for i, (name, detail) in enumerate(stages):
        y = (len(stages) - i - 1) * pitch
        box = FancyBboxPatch((0, y - height/2), width, height,
                             boxstyle="round,pad=0,rounding_size=7",
                             facecolor="white", edgecolor="black", linewidth=1.2)
        ax.add_patch(box)
        ax.text(width/2, y + 8, name, ha="center", va="center", fontsize=14, fontweight="bold")
        ax.text(width/2, y - 9, detail, ha="center", va="center", fontsize=11)
        if i < len(stages) - 1:
            ax.annotate("", xy=(width/2, y - height/2 - gap), xytext=(width/2, y - height/2),
                        arrowprops={"arrowstyle": "-|>", "color": "black", "lw": 1.2})
    fig.suptitle("Set 7 | Stage 2 processing workflow")
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)

def input_figures(root,data,channels,coords,contacts,times,owner,fs,best,landmarks,radius_um,*,proto_matches=None, second_ring_applied=None):
    folder = root/"Main_Figures"
    folder.mkdir(exist_ok=True)
    names = ["Negative trough","Positive peak","Waveform center","Rising crossing"]
    stages = [("NEO event windows","Stage 1 detections on the filtered voltage"),
              ("Local multichannel association","Reciprocal timing and waveform agreement"),
              ("One owner per event group","Strongest local peak-to-peak voltage first"),
              ("Event-based alignment",f"One landmark for all channels: {names[best]}"),
              ("Multichannel template and realignment","Fit each event; center the channel template"),
              ("Channel-based PCA","High-variance contact and time features")]
    if proto_matches is not None:
        stages[1:3]=[("Local proto-events","Find strong voltage extrema near NEO triggers"),
                     ("Multichannel event waveforms","Group by mode and footprint; check weak voltage paths")]
    if second_ring_applied is not None:
        stages.insert(3, ("Second-ring review", "Apply supported links" if second_ring_applied else "Record candidate links for validation"))
    draw_workflow(stages, folder/"00_workflow.png")

    offsets=np.arange(-round(.0005*fs),round(.0015*fs)+1)
    t=offsets*1000/fs
    if 44 in channels:
        ch=44
        local=contacts[ch]
        adjacent=sorted(c for c in local if c!=ch)
        matches={c:set() for c in adjacent}
        matched_events={}
        if proto_matches is not None:
            # A group centered on another electrode can extend beyond CH44's panel.
            for row,neighbors in proto_matches.items():
                displayed = matches.keys() & neighbors
                if displayed:
                    matched_events[row] = displayed
                for c in displayed:
                    matches[c].add(row)
        else:
            with (root/"neighbor_pairs.csv").open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    a,b=int(row["ch_a"]),int(row["ch_b"])
                    if ch not in (a,b) or row["status"]!="linked":
                        continue
                    neighbor=b if a==ch else a
                    i=int(row["row_a"] if a==ch else row["row_b"])
                    matches[neighbor].add(i)
                    matched_events.setdefault(i,set()).add(neighbor)
        fig=plt.figure(figsize=(13,8.5),constrained_layout=True)
        grid=fig.add_gridspec(2,2)
        maps=grid[0,0].subgridspec(1,2,width_ratios=[1,2.3])
        full,zoom=fig.add_subplot(maps[0]),fig.add_subplot(maps[1])
        x0,y0=coords[ch]
        for c in channels:
            x,y=coords[c]
            color="#b64a23" if c==ch else "#216da1" if c in local else ".72"
            full.scatter(x,y,c=color,s=16)
            if max(abs(x-x0),abs(y-y0))<=radius_um*1.45:
                zoom.scatter(x,y,c=color,s=30)
                zoom.annotate(str(c),(x,y),xytext=(3,4),textcoords="offset points")
        span=radius_um*1.45
        full.add_patch(Circle((x0,y0),radius_um,fill=False,ls="--",color=".4"))
        zoom.add_patch(Circle((x0,y0),radius_um,fill=False,ls="--",color=".4"))
        zoom.set(xlim=(x0-span,x0+span),ylim=(y0-span,y0+span))
        for ax,title in ((full,"Full probe"),(zoom,f"CH44 | {radius_um:g} µm neighborhood")):
            ax.set(aspect="equal",xlabel="X (µm)",ylabel="Y (µm)",title=title)
        for location,keys,counts,title in ((grid[0,1],local,[len(times[c]) for c in local],"Stage 1 NEO detections"),
                                           (grid[1,0],adjacent,[len(matches[c]) for c in adjacent],("CH44 detections sharing a reconstructed event" if proto_matches is not None else "CH44 detections matched to each neighbor"))):
            ax=fig.add_subplot(location)
            bars=ax.bar([f"CH{c}" for c in keys],counts,color=["#b64a23" if c==ch else "#216da1" for c in keys])
            ax.bar_label(bars,labels=[f"{v:,}" for v in counts],padding=3)
            ax.set(ylabel="Detections",title=title)
            ax.margins(y=.15)
        ax=fig.add_subplot(grid[1,1])
        if matched_events:
            i=max(matched_events,key=lambda i:(len(matched_events[i]),-i))
            center=times[ch][i]
            for c in local:
                trace=data[f"filtered_uV_CH{c}"]
                valid=(center+offsets>=0)&(center+offsets<len(trace))
                linked=c in matched_events[i]
                label="anchor" if c==ch else "matched" if linked else "unmatched"
                ax.plot(t[valid],trace[center+offsets[valid]],ls="-" if linked or c==ch else "--",label=f"CH{c} | {label}")
            ax.axvline(0,color=".5",ls=":")
            ax.legend(loc="lower right",frameon=False)
            ax.set_title(f"Matched waveform example | {center/fs:.4f} s")
        else:
            ax.set_title("No linked CH44 examples")
        ax.set(xlabel="Time from CH44 NEO peak (ms)",ylabel="Filtered voltage (µV)")
        save_panel(fig,folder,"01b_CH44_local_association","CH44 | Local multichannel association")
        landmark_waveforms(root,ch,data["filtered_uV_CH44"],times[ch],fs,"02_landmark_comparison",landmarks)


def fit_figures(folder,root,handoff,channels):
    if not channels:
        return
    fig,axes=plt.subplots(1,len(channels),figsize=(4.5*len(channels),3.8),squeeze=False,constrained_layout=True)
    for ax,ch in zip(axes.flat,channels):
        with np.load(root/f"CH{ch}"/"templates.npz") as z:
            time=z["offsets_samples"]*1000/z["fs"]
            for j,c in enumerate(z["channels"]):
                used=c in z["matching_channels"]
                ax.plot(time,z["initial_uV"][j],label=f"CH{c}",alpha=1 if used else .45,ls="-" if used else ":")
            ax.set_title(f"CH{ch} | {len(z['matching_channels'])} fit contacts")
            ax.legend(loc="lower right",frameon=False)
    fig.supxlabel("Time from selected landmark (ms)")
    fig.supylabel("Template voltage (µV)")
    save_panel(fig,root/"QC_Figures","04_initial_templates","Initial templates | Solid lines mark fitting contacts")
    for ch in (c for c in channels if c==44):
        path=root/f"CH{ch}"/"shift_example.npz"
        if not path.exists():
            continue
        with np.load(path) as z:
            fig,(a,b)=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
            i=int(z["best_index"])
            a.plot(z["shift_ms"],z["rms_uV"])
            a.plot(z["shift_ms"][i],z["rms_uV"][i],"o",color="#ba532a")
            a.set(xlabel="Candidate shift (ms)",ylabel="Fit RMS on selected contacts (µV)",title=f"Minimum at {z['shift_ms'][i]:+.4f} ms")
            for key,style in (("template","k--"),("before","C0-"),("after","C1-")):
                b.plot(z["time_ms"],z[key],style,label=key)
            b.set(xlabel="Relative time (ms)",ylabel=f"CH{ch} voltage (µV)")
            b.legend(loc="lower right",frameon=False)
            name = "05_shift_search" if ch == 44 else f"05_CH{ch}_shift_search"
            save_panel(fig,folder,name,f"CH{ch} | One event | Landmark sample {int(z['reference_sample'])}")
def pca_detail(folder,handoff,ch):
    with np.load(handoff/f"CH{ch}_pooled.npz") as z:
        xy=z["scores"][:,:2]
        good=np.flatnonzero(np.isfinite(xy).all(axis=1))
        wave=z["waveforms_uV"]
        contacts=z["channels"]
        time=z["offsets_samples"]*1000/z["fs"]
        percent=z["explained_percent"]
    fig=plt.figure(figsize=(13,4.5),constrained_layout=True)
    layout=fig.add_gridspec(2,3,height_ratios=(1,.09))
    a,b,c=[fig.add_subplot(layout[0,col]) for col in range(3)]
    if len(good):
        x,y=xy[good].T
        density=a.hexbin(x,y,gridsize=40,mincnt=1,bins="log",cmap="Blues")
        fig.colorbar(density,ax=a,label="Events per bin")
        b.scatter(x,y,color="#216da1",s=5,alpha=.45,linewidths=0,label=f"Events | {len(x):,}")
        b.legend(frameon=False,loc="upper right")
        b.set_xlim(a.get_xlim())
        b.set_ylim(a.get_ylim())
        order=good[np.argsort(x,kind="stable")]
        n=max(1,len(order)//10)
        tails=[wave[tail].mean(axis=0) for tail in (order[:n],order[-n:])]
        gap=max(1.,2.2*max(np.max(np.abs(v)) for v in tails))
        levels=gap*np.arange(len(contacts))
        for avg,color,label in zip(tails,("#216da1","#b64a23"),("Low PC1 decile","High PC1 decile")):
            for j,line in enumerate(avg):
                c.plot(time,line+levels[j],color=color,label=label if j==0 else None)
        c.set(yticks=levels,yticklabels=[f"CH{k}" for k in contacts])
        legend_ax=fig.add_subplot(layout[1,2])
        legend_ax.set_axis_off()
        handles,labels=c.get_legend_handles_labels()
        legend_ax.legend(handles,labels,loc="center right",ncol=2,frameon=False)
    for ax,title in ((a,"Pooled event density"),(b,"Same events")):
        ax.set(xlabel=f"PC1 | {percent[0]:.1f}%",ylabel=f"PC2 | {percent[1]:.1f}%",title=title)
    c.set(xlabel="Relative time (ms)",title="Mean waveforms | PC1 tails")
    save_panel(fig,folder,f"07_CH{ch}_pooled_PCA",f"CH{ch} | Channel-based waveform PCA")
def trough_comparison(folder, comparison):
    methods = ("peak", "curvature_center", "rising_crossing", "maximum_rising_slope")
    labels = ("Positive peak", "Waveform center", "Rising crossing", "Rising slope (QC only)")
    per_channel = {}
    for row in comparison:
        per_channel.setdefault(row[0], {})[row[1]] = row
    fig, axes = plt.subplots(2,2,figsize=(13,8),constrained_layout=True)
    colors = ("#216da1","#bdbdbd","#c26b3d")
    outcomes = ("Lower with trough","Equal","Lower with alternative")
    paired_titles = ("Paired comparisons of median fit RMS",
                     "Paired comparisons of boundary-hit rate")
    with (folder/"03_trough_comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["metric","alternative","channel","trough_value","alternative_value","difference"])
        for panel,(col,unit,title) in enumerate(((7,1,"Median fit RMS (µV)"),(8,100,"Boundary-hit rate (%)"))):
            top,bottom = axes[:,panel]
            ordered = ("trough", *methods)
            # Absolute medians use the same channels for all five methods.
            complete = [[rows[m][col]*unit for m in ordered] for rows in per_channel.values()
                        if all(m in rows and np.isfinite(rows[m][col]) for m in ordered)]
            if complete:
                medians = np.median(complete,axis=0)
                bars = top.barh(range(5),medians,color=[colors[0]]+["#b5c4ce"]*4)
                top.bar_label(bars,fmt="%.2f",padding=4)
                top.margins(x=.18)
            top.set(yticks=range(5),yticklabels=("Negative trough",*labels),xlabel=title,
                    title=f"Median across {len(complete)} channels")
            top.invert_yaxis()
            right = bottom.get_yaxis_transform()
            for i,method in enumerate(methods):
                diffs = []
                for ch,rows in per_channel.items():
                    trough,other = rows["trough"][col]*unit,rows[method][col]*unit
                    if np.isfinite(trough) and np.isfinite(other):
                        diffs.append(other-trough)
                        metric = "Boundary-hit rate (percentage points)" if col==8 else title
                        writer.writerow([metric,method,ch,trough,other,other-trough])
                x=np.asarray(diffs)
                counts=(int((x>0).sum()),int((x==0).sum()),int((x<0).sum()))
                start=0
                for count,color,outcome in zip(counts,colors,outcomes):
                    bottom.barh(i,count,left=start,color=color,label=outcome if i==0 else None)
                    start+=count
                bottom.text(1.02,i," / ".join(map(str,counts)),transform=right,va="center",fontsize=10)
            bottom.set(yticks=range(4),yticklabels=labels,xlabel="Number of channels",
                       ylabel="Alternative alignment method",title=paired_titles[panel])
            bottom.invert_yaxis()
            bottom.legend(loc="upper center",bbox_to_anchor=(.5,-.22),ncol=3,frameon=False,fontsize=9)
    save_panel(fig,folder,"03_trough_comparison","Held-out alignment performance | Lower values are better")


def shift_range_figure(root,rows,shift,rms):
    fig,ax=plt.subplots(figsize=(8,4.5),constrained_layout=True)
    ax.axvspan(-.2,.2,color=".9",label="Production search range")
    for row,curve in zip(rows,rms):
        line,=ax.plot(shift,curve,label=f"Row {row}")
        i=np.argmin(curve)
        ax.plot(shift[i],curve[i],"o",color=line.get_color(),ms=4)
    ax.set(xlabel="Shift from deepest trough (ms)",ylabel="Multichannel fit RMS (µV)")
    ax.legend(bbox_to_anchor=(1.01,1),loc="upper left",frameon=False)
    save_panel(fig,root/"QC_Figures","08_CH55_shift_sensitivity","CH55 | Extended search for persistent boundary hits")


def subgroup_template_figure(root,time,contacts,means,high,ratio,improvement):
    fig,axes=plt.subplots(1,4,figsize=(15,4),constrained_layout=True)
    for j,(name,color) in enumerate((("Other PC1","#216da1"),("High PC1","#b64a23"))):
        for ax,ch in zip(axes[:2],(64,39)):
            ax.plot(time,means[j,contacts==ch][0],color=color,label=name)
            ax.set(title=f"CH{ch} training mean",xlabel="Relative time (ms)",ylabel="Voltage (µV)")
        for ax,metric in zip(axes[2:],(ratio,improvement)):
            values=metric[(high==bool(j))&np.isfinite(metric)]
            if len(values):
                ax.boxplot(values,positions=[j],widths=.5,showfliers=False)
    axes[0].legend(loc="lower right",frameon=False)
    for ax in axes[2:]:
        ax.set(xticks=[0,1],xticklabels=["Other","High PC1"])
    axes[2].set(title="Held-out amplitude ratio",ylabel="CH39 / CH64 peak-to-peak")
    axes[3].axhline(0,ls="--",color=".5")
    axes[3].set(title="Held-out RMS reduction",ylabel="Pooled minus group RMS (µV)")
    save_panel(fig,root/"QC_Figures","08_CH64_template_comparison","CH64 | Exploratory two-template comparison")


def residual_waveform_figure(root,contacts,time,rows,observed,predicted,residual,scaled,tail,examples):
    fig,axes=plt.subplots(len(examples)+1,len(contacts),squeeze=False,sharex=True,sharey="row",
                          figsize=(3.7*len(contacts)+1,2.35*(len(examples)+1)),constrained_layout=True)
    for col,ch in enumerate(contacts):
        axes[0,col].set_title(f"CH{ch}")
        for line,i in enumerate(examples):
            ax=axes[line,col]
            ax.plot(time,observed[i,col],color="#216da1",label="Event")
            ax.plot(time,predicted[i,col],"--",color="#b64a23",label="Scaled template")
            if col==0:
                ax.set_ylabel(f"Row {rows[i]}\n{scaled[i]:.1f} µV RMS\nVoltage (µV)")
            if line==0 and col==len(contacts)-1:
                ax.legend(loc="lower right",frameon=False)
        # RMS over events at each sample avoids cancellation of opposite-signed residuals.
        ax=axes[-1,col]
        ax.plot(time,np.sqrt(np.mean(residual[tail,col]**2,axis=0)),color="#216da1",label="High-residual group")
        ax.plot(time,np.sqrt(np.mean(residual[:,col]**2,axis=0)),ls="--",color=".45",label="All events")
        ax.set_xlabel("Fit-relative time (ms)")
        if col==0:
            ax.set_ylabel("Residual RMS (µV)")
        if col==len(contacts)-1:
            ax.legend(loc="lower right",frameon=False)
    save_panel(fig,root/"QC_Figures","06f_CH64_residual_waveforms",
               f"CH64 | Waveforms after amplitude scaling | Highest 5% of residuals (n = {len(tail)})")
