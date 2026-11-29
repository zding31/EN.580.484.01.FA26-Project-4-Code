"""Waveform landmark selection, template alignment, and PCA handoff for Step 3."""
import csv

import numpy as np

from stage2_report import residual_waveform_figure, shift_range_figure, subgroup_template_figure

METHODS = ("trough", "peak", "curvature_center", "rising_crossing")
PHASES = 10
SINC_HALF = 6


def shift_ticks(fs,limit_ms=.2):
    limit = int(np.floor(limit_ms / 1000 * fs * PHASES + 1e-9))
    return np.arange(-limit, limit + 1)


def fit_event_shifts(data, references, channels, selected, template, offsets, fs, example_file=None, *, limit_ms=.2, curve_output=None):
    time_ms = offsets * 1000 / fs
    core = (time_ms >= -0.4) & (time_ms <= 0.6)
    # Ten subdivisions per sample and a six-sample Lanczos-windowed sinc kernel.
    subdivisions = PHASES
    ticks = shift_ticks(fs,limit_ms)
    limit = ticks[-1]
    half = SINC_HALF
    taps = np.arange(-half, half + 1)
    pad = half + int(np.ceil(limit / subdivisions))
    n_samples = int(data[f"filtered_uV_CH{channels[0]}"].size)
    safe = (references + offsets[0] - pad >= 0) & (references + offsets[-1] + pad < n_samples)
    valid_rows = np.flatnonzero(safe)
    before = np.full(len(references), np.nan)
    after = before.copy()
    shifts = before.copy()
    boundary = np.zeros(len(references), dtype=bool)
    updated = np.full_like(template, np.nan)
    baseline = np.full_like(template, np.nan)
    aligned = np.empty((len(valid_rows), len(channels), len(offsets)), dtype=np.float64)
    if len(valid_rows):
        extended = np.arange(offsets[0] - pad, offsets[-1] + pad + 1)
        indices = references[safe, None] + extended
        clips = np.stack([data[f"filtered_uV_CH{ch}"][indices] for ch in channels], axis=1)
        errors = np.zeros((len(valid_rows), len(ticks)))
        # Interpolate each fractional phase once; integer offsets are slices of it.
        core_start = pad - half + np.flatnonzero(core)[0]
        width = int(core.sum())
        windows = np.lib.stride_tricks.sliding_window_view(clips[:, selected], len(taps), axis=-1)
        kernels = []
        for phase in range(subdivisions):
            delta = phase / subdivisions - taps
            kernel = np.sinc(delta) * np.sinc(delta / half) * (np.abs(delta) < half)
            kernels.append(kernel / kernel.sum())
            if phase == 0:
                interp = clips[:, selected, half:-half]
            else:
                interp = np.einsum("ectk,k->ect", windows, kernels[-1])
            for j in np.flatnonzero(ticks % subdivisions == phase):
                start = core_start + ticks[j] // subdivisions
                difference = interp[:, :, start:start + width] - template[selected][:, core]
                errors[:, j] = np.mean(difference**2, axis=(1, 2))
        if curve_output is not None:
            curve_output.update(ticks=ticks, rms=np.sqrt(errors))
        # Prefer the smallest displacement if several shifts have the same error.
        nearest = np.argsort(np.abs(ticks), kind="stable")
        best = nearest[np.argmin(errors[:, nearest], axis=1)]
        best_ticks = ticks[best]
        shifts[safe] = best_ticks / subdivisions
        before[safe] = np.sqrt(errors[:, limit])
        after[safe] = np.sqrt(errors[np.arange(len(best)), best])
        boundary[safe] = (np.abs(best_ticks) == limit) & (limit > 0)
        baseline = clips[:, :, pad:pad + len(offsets)].mean(axis=0, dtype=np.float64)
        for tick in np.unique(best_ticks):
            whole, phase = divmod(int(tick), subdivisions)
            start = pad + whole
            members = best_ticks == tick
            if phase:
                segment = clips[members, :, start-half:start+len(offsets)+half]
                aligned[members] = np.lib.stride_tricks.sliding_window_view(segment, len(taps), axis=-1) @ kernels[phase]
            else:
                aligned[members] = clips[members, :, start:start+len(offsets)]
        updated = aligned.mean(axis=0)
        if example_file is not None:
            # Show a typical nonzero correction when available; keep its actual objective curve.
            nonzero = np.flatnonzero(best_ticks != 0)
            i = nonzero[np.argmin(np.abs(np.abs(best_ticks[nonzero]) -
                                         np.median(np.abs(best_ticks[nonzero]))))] if len(nonzero) else 0
            np.savez(example_file, reference_sample=references[valid_rows[i]], fs=fs,
                     time_ms=time_ms, shift_ms=ticks*1000/(PHASES*fs),
                     rms_uV=np.sqrt(errors[i]), best_index=best[i], template=template[0],
                     before=clips[i, 0, pad:pad+len(offsets)], after=aligned[i, 0])

    return safe, shifts, boundary, before, after, aligned, baseline, updated



def write_csv(path, header, records):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(records)


def landmarks(trace, times, fs, include_slope=False):
    radius = round(.0005*fs)
    pos = np.arange(-radius,radius+1)
    ix = times[:,None] + np.arange(-radius-1,radius+2)
    safe = (ix[:,0]>=0) & (ix[:,-1]<len(trace))
    win = trace[np.clip(ix,0,len(trace)-1)].astype(float)
    left, x, right = win[:,:-2],win[:,1:-1],win[:,2:]
    peaks = (x>0)&(x>left)&(x>=right)
    troughs = (x<0)&(x<left)&(x<=right)
    curvature = np.abs(left - 2*x + right)
    mass = curvature.sum(axis=1)
    center = np.divide(curvature@pos,mass,out=np.zeros(len(times)),where=mass>0)
    crossings = (x[:,:-1]<0)&(x[:,1:]>=0)
    first = crossings.argmax(axis=1)
    row = np.arange(len(times))
    ix_cross = first+(np.abs(x[row,first+1])<np.abs(x[row,first]))
    shifts = [pos[np.where(troughs,x,np.inf).argmin(1)],
              pos[np.where(peaks,x,-np.inf).argmax(1)], np.rint(center).astype(int), pos[ix_cross]]
    valid = [troughs.any(1),peaks.any(1),mass>0,crossings.any(1)]
    if include_slope:
        slope = right-left
        shifts.append(pos[slope.argmax(axis=1)])
        valid.append(slope.max(axis=1)>0)
    return np.stack([np.where(safe & v,times+d,-1) for d,v in zip(shifts,valid)])


def local_data(data, contacts):
    return {f"filtered_uV_CH{c}":data[f"filtered_uV_CH{c}"] for c in contacts}


def clips_at(local, contacts, centers, offsets):
    ix = centers[:,None]+offsets
    return np.stack([local[f"filtered_uV_CH{c}"][ix] for c in contacts],axis=1)


def compare_ch55_troughs(root, local, contacts, times, rows, deepest, train, test, offsets, fs, row_key="stage1_row"):
    """Diagnostic only: same held-out split and contacts as the array comparison."""
    trace = local["filtered_uV_CH55"]
    radius = round(.0005*fs)
    pos = np.arange(-radius,radius+1)
    ix = times[:,None] + np.arange(-radius-1,radius+2)
    padded = trace[np.clip(ix,0,len(trace)-1)]
    x = padded[:,1:-1]
    good = (x<0) & (x<padded[:,:-2]) & (x<=padded[:,2:])
    min_depth_fraction = .5
    depth = -trace[np.maximum(deepest,0)]
    good &= (-x >= min_depth_fraction*depth[:,None]) & (deepest[:,None]>=0)
    # Among equidistant minima take the deeper one, then the earlier sample.
    distance = np.where(good,np.abs(pos),radius+1)
    closest = good & (distance == distance.min(axis=1,keepdims=True))
    nearest = times + pos[np.where(closest,x,np.inf).argmin(axis=1)]
    nearest = np.where(closest.any(axis=1),nearest,-1)
    pad = SINC_HALF + int(np.ceil(shift_ticks(fs)[-1]/PHASES))
    usable = (nearest+offsets[0]-pad>=0) & (nearest+offsets[-1]+pad<len(trace))
    train,test = train[usable[train]],test[usable[test]]
    if len(train)<2 or not len(test):
        return
    details = []
    summaries = []
    markers = []
    fits = []
    for name,ref in (("deepest",deepest),("nearest_qualified",nearest)):
        template = clips_at(local,contacts,ref[train],offsets).mean(axis=0,dtype=float)
        safe,shift,hit,_,error,*_ = fit_event_shifts(local,ref[test],contacts,
            np.ones(len(contacts),bool),template,offsets,fs)
        if not safe.all():
            raise ValueError("CH55 diagnostic window mismatch")
        details.extend(zip([name]*len(test),rows[test],times[test],ref[test],trace[ref[test]],
                           -trace[ref[test]]/depth[test],shift*1000/fs,hit,error))
        summaries.append((name,len(train),len(test),min_depth_fraction,int((hit&(shift<0)).sum()),
                          int((hit&(shift>0)).sum()),float(np.median(error))))
        markers.append(ref[test])
        fits.append((shift, hit, error))
    write_csv(root/"CH55"/"trough_rule_events.csv",["rule",row_key,"neo_sample","landmark_sample",
              "landmark_uV","depth_fraction","fit_shift_ms","at_limit","rms_uV"],details)
    write_csv(root/"CH55"/"trough_rule_summary.csv",["rule","train_n","test_n","min_relative_depth_for_nearest",
              "negative_hits","positive_hits","median_rms_uV"],summaries)
    old_shift,old_hit,old_error = fits[0]
    new_shift,new_hit,new_error = fits[1]
    transition = np.select([old_hit & ~new_hit, ~old_hit & new_hit, old_hit & new_hit],
                           ["resolved", "new", "both"], default="neither")
    delta = new_error-old_error
    write_csv(root/"CH55"/"trough_rule_pairs.csv",
              [row_key,"neo_sample","deepest_landmark_sample","nearest_landmark_sample",
               "deepest_shift_ms","nearest_shift_ms","deepest_at_limit","nearest_at_limit","transition",
               "deepest_rms_uV","nearest_rms_uV","delta_rms_nearest_minus_deepest_uV"],
              zip(rows[test],times[test],*markers,old_shift*1000/fs,new_shift*1000/fs,old_hit,new_hit,
                  transition,old_error,new_error,delta))
    both = np.flatnonzero(old_hit & new_hit)
    if len(both):
        curves = {}
        template = clips_at(local,contacts,deepest[train],offsets).mean(axis=0,dtype=float)
        safe,*_ = fit_event_shifts(local,markers[0][both],contacts,np.ones(len(contacts),bool),
                                   template,offsets,fs,limit_ms=.4,curve_output=curves)
        if safe.any():
            displacement = curves["ticks"]*1000/(PHASES*fs)
            event_rows = rows[test[both[safe]]]
            write_csv(root/"CH55"/"expanded_shift_curves.csv",[row_key,"shift_ms","rms_uV"],
                      ((r,t,e) for r,curve in zip(event_rows,curves["rms"]) for t,e in zip(displacement,curve)))
            shift_range_figure(root,event_rows,displacement,curves["rms"])



def compare_methods(data, channels, neighborhoods, times, groups, fs, root, *, compact=False, proto=False):
    offsets = np.arange(-round(.0004*fs),round(.0006*fs)+1)
    pad = SINC_HALF + int(np.ceil(shift_ticks(fs)[-1]/PHASES))
    results, evidence, references = [], [], {}
    for ch in channels:
        contacts = neighborhoods[ch]
        local = local_data(data,contacts)
        trace = local[f"filtered_uV_CH{ch}"]
        all_refs = landmarks(trace,times[ch][groups[ch]],fs,include_slope=True)
        refs = all_refs[:len(METHODS)]
        references[ch] = refs
        valid = (refs+offsets[0]-pad>=0)&(refs+offsets[-1]+pad<len(trace))
        paired = np.flatnonzero(valid.all(axis=0))
        rng = np.random.default_rng(7800+int(ch))
        perm = rng.permutation(paired)
        test_n = min(128,len(perm)//3)
        test, train = perm[:test_n],perm[test_n:test_n+512]
        channel_folder = root/f"CH{ch}"
        if not compact:
            channel_folder.mkdir()
            np.savez(channel_folder/"landmark_candidates.npz",**{("reconstructed_event_ids" if proto else "stage1_owner_rows"):groups[ch]},methods=METHODS,
                     landmark_samples=refs,fit_window_valid=valid,train_owner_rows=groups[ch][train],
                     test_owner_rows=groups[ch][test])
        if ch == 55 and not compact:
            compare_ch55_troughs(root,local,contacts,times[ch][groups[ch]],groups[ch],refs[0],train,test,offsets,fs,"reconstructed_event" if proto else "stage1_row")
        scores = []
        for k, method in enumerate(METHODS if compact else (*METHODS, "maximum_rising_slope")):
            loss = boundary = np.nan
            # The diagnostic slope must support the exact production train/test rows.
            ref = all_refs[k]
            usable = (ref+offsets[0]-pad>=0)&(ref+offsets[-1]+pad<len(trace))
            if test_n and len(train)>=2 and usable[test].all() and usable[train].all():
                initial = clips_at(local,contacts,ref[train],offsets).mean(axis=0,dtype=float)
                safe,_,hit,_,after,*_ = fit_event_shifts(
                    local,ref[test],contacts,np.ones(len(contacts),bool),initial,offsets,fs)
                if not safe.all():
                    raise ValueError("Comparison window mismatch")
                loss, boundary = np.median(after), hit.mean()
            if k < len(METHODS):
                scores.append(loss)
            results.append((ch, method, len(groups[ch]),int(usable.sum()),len(paired),len(train),
                            test_n,loss,boundary))
        if np.isfinite(scores).all():
            # Rank within each channel to avoid high-voltage contacts dominating the choice.
            scores = np.asarray(scores)
            evidence.append([1+(scores<v).sum()+.5*((scores==v).sum()-1) for v in scores])
    write_csv(root/"alignment_comparison.csv",
              ["channel","method","owners","eligible","paired","train_n","test_n","test_median_rms_uV",
               "test_boundary_fraction"],results)
    ranks = np.mean(evidence,axis=0) if evidence else np.full(len(METHODS),np.nan)
    if compact and not evidence:
        raise ValueError("No channel has enough paired reconstructed events to select an alignment method")
    best = int(np.argmin(ranks)) if evidence else 0
    write_csv(root/"alignment_selection.csv",["method","channels_scored","mean_within_channel_rank","selected"],
              [(m,len(evidence),r,i==best) for i,(m,r) in enumerate(zip(METHODS,ranks))])
    return best,references,results


def interpolated_clips(local, contacts, ticks, offsets):
    """Re-extract continuous voltage at the final integer + fractional time."""
    whole, phases = np.divmod(ticks, PHASES)
    clips = np.empty((len(ticks),len(contacts),len(offsets)),dtype=np.float32)
    taps = np.arange(-SINC_HALF,SINC_HALF+1)
    for phase in np.unique(phases):
        mask = phases==phase
        if phase==0:
            clips[mask] = clips_at(local,contacts,whole[mask],offsets)
            continue
        delta = phase/PHASES-taps
        kernel = np.sinc(delta)*np.sinc(delta/SINC_HALF)*(np.abs(delta)<SINC_HALF)
        extended = np.arange(offsets[0]-SINC_HALF,offsets[-1]+SINC_HALF+1)
        raw = clips_at(local,contacts,whole[mask],extended)
        clips[mask] = np.lib.stride_tricks.sliding_window_view(raw,len(taps),axis=-1)@(kernel/kernel.sum())
    return clips


def process_channel(data,ch,contacts,xy,times,rows,refs,method,fs,run_id,root,handoff,*,compact=False,proto=False,
                    anchor_samples=None, noise_uV=None):
    local = local_data(data,contacts)
    row_key="reconstructed_event" if proto else "stage1_row"
    length = len(local[f"filtered_uV_CH{ch}"])
    wide = round(.0015*fs)
    offsets = np.arange(-wide,wide+1)
    export = np.arange(-round(.0005*fs),wide+1)
    core = (offsets*1000/fs>=-.4)&(offsets*1000/fs<=.6)
    pad = SINC_HALF + int(np.ceil(shift_ticks(fs)[-1]/PHASES))
    good = (refs>=0)&(refs-wide-pad>=0)&(refs+wide+pad<length)
    status = dict(zip(rows,np.where(refs<0,"no_landmark","recording_edge")))
    rr,ref = rows[good], refs[good]
    t0 = np.full((len(contacts),len(offsets)),np.nan)
    selected = np.zeros(len(contacts),bool)
    selected[0] = True
    sd = np.nan
    if len(rr):
        raw = clips_at(local,contacts,ref,offsets)
        t0 = raw.mean(axis=0,dtype=float)
        height = np.ptp(t0[:,core],axis=1)
        center = int(np.argmax(height))
        sd = np.sqrt(raw[:,center,core].var(axis=0,dtype=float).mean())
        selected = (height>=.2*height[center])&(height>2*sd)
        selected[center] = True
        del raw
    safe,shift,hit,before,after,aligned,_,updated = fit_event_shifts(
        local,ref,contacts,selected,t0,offsets,fs,
        root/f'CH{ch}'/'shift_example.npz' if ch == 44 and not compact else None)
    if not safe.all():
        raise ValueError("Invalid fit window")
    # A single translation per template preserves relative times within the group.
    curvature = np.abs(np.diff(updated[selected],n=2,axis=1)).sum(axis=0)
    center_tick = int(np.rint(PHASES*(curvature@offsets[1:-1])/curvature.sum())) if len(rr) and curvature.sum()>0 else 0
    ticks = ref*PHASES+np.rint(shift*PHASES).astype(np.int64)+center_tick
    whole = ticks//PHASES
    keep = (whole+export[0]-SINC_HALF>=0)&(whole+export[-1]+SINC_HALF<length)
    if ch == 64 and keep.any() and not compact:
        # Use precisely the fit window and initial template used for the recorded RMS.
        template = t0[selected][:,core].ravel()
        energy = template @ template
        if energy > 0:
            clips = aligned[keep][:,selected][:,:,core].reshape(int(keep.sum()),-1)
            gain = np.maximum(0.,(clips @ template)/energy)
            scaled = np.sqrt(np.mean((clips-gain[:,None]*template)**2,axis=1))
            ptp = np.ptp(aligned[keep,0][:,core],axis=1)
            write_csv(root/"CH64"/"amplitude_fit.csv",[row_key,"neo_sample","fit_shift_samples",
                      "at_limit","owner_core_vpp_uV","template_gain","original_rms_uV","scaled_rms_uV"],
                      zip(rr[keep],times[rr[keep]],shift[keep],hit[keep],ptp,gain,after[keep],scaled))
            fit_contacts = contacts[selected]
            observed = clips.reshape(len(scaled),len(fit_contacts),int(core.sum()))
            predicted = gain[:,None,None]*template.reshape(1,len(fit_contacts),int(core.sum()))
            residual = observed-predicted
            per_contact = np.sqrt(np.mean(residual**2,axis=2))
            # Stable rank order gives an exact tail size even for tied RMS values.
            n_tail = int(np.ceil(.05*len(scaled)))
            tail = np.argsort(-scaled,kind="stable")[:n_tail]
            # Show three severities within the upper tail, away from a single worst outlier.
            example_ranks = np.unique(np.rint(np.array([.25,.50,.75])*(n_tail-1)).astype(int))
            examples = tail[example_ranks]
            write_csv(root/"CH64"/"high_scaled_residual_events.csv",
                      [row_key,"neo_sample","rank_by_scaled_rms","shown_in_figure","template_gain",
                       "at_limit","original_rms_uV","scaled_rms_uV",
                       *[f"CH{c}_residual_rms_uV" for c in fit_contacts]],
                      zip(rr[keep][tail],times[rr[keep]][tail],np.arange(1,n_tail+1),np.isin(tail,examples),
                          gain[tail],hit[keep][tail],after[keep][tail],scaled[tail],*per_contact[tail].T))
            residual_waveform_figure(root,fit_contacts,offsets[core]*1000/fs,rr[keep],
                                     observed,predicted,residual,scaled,tail,examples)

    del aligned
    rr,ref,ticks,shift,hit,before,after = (a[keep] for a in (rr,ref,ticks,shift,hit,before,after))
    status.update(dict.fromkeys(rr,"exported"))
    wave = interpolated_clips(local,contacts,ticks,export)
    n = len(rr)
    core_out = (export*1000/fs>=-.4)&(export*1000/fs<=.6)
    x = wave[:,selected][:,:,core_out].reshape(n,int(selected.sum()*core_out.sum())).astype(float)
    idx = np.array([],dtype=int)
    mean = np.empty(0)
    load = np.empty((0,0))
    scores,percent = np.full((n,3),np.nan),np.full(3,np.nan)
    if n>=2:
        idx = np.argsort(-x.var(axis=0),kind="stable")[:100]
        x = x[:,idx]
        mean = x.mean(0)
        u,s,vt = np.linalg.svd(x-mean,full_matrices=False)
        k = min(3,len(s),n-1)
        load = vt[:k]
        if s[0]>0:
            scores[:,:k] = u[:,:k]*s[:k]
            percent[:k] = 100*s[:k]**2/(s@s)
    ids = np.array([f"CH{ch}:{r}" for r in rr],dtype=str)
    final = ticks/PHASES
    if compact:
        return status,rr,ticks,scores,contacts[selected],shift,hit,after
    total_shift = final-ref
    names = np.full(n,method,dtype=f"U{len(method)}")
    final_template = wave.mean(axis=0,dtype=float) if n else np.full((len(contacts),len(export)),np.nan)
    spatial = {}
    if noise_uV is not None:
        peak = np.max(np.abs(wave[:,:,core_out]),axis=2)
        snr = np.divide(peak,noise_uV,out=np.zeros_like(peak),where=noise_uV>0)
        spatial = dict(contact_noise_uV=noise_uV,contact_peak_snr=snr,
                       contact_weight=np.clip((snr-2.)/2.,0.,1.),
                       event_anchor_sample=anchor_samples[rr])
    np.savez(handoff/f"CH{ch}_pooled.npz",channels=contacts,coordinates_um=xy,stage1_run_id=run_id,
             fs=fs,offsets_samples=export,**{("reconstructed_event_ids" if proto else "stage1_event_rows"):rr},neo_samples=times[rr],event_id=ids,
             landmark=names,landmark_samples=ref,shift_samples=total_shift,fit_shift_samples=shift,
             template_shift_samples=center_tick/PHASES,final_sample=final,final_integer_sample=ticks//PHASES,
             final_fractional_sample=(ticks%PHASES)/PHASES,at_limit=hit,rms_uV=after,rms_before_uV=before,
             waveforms_uV=wave,scores=scores,explained_percent=percent,feature_mean_uV=mean,pca_loadings=load,
             feature_channels=np.repeat(contacts[selected],core_out.sum())[idx],
             feature_offsets_samples=np.tile(export[core_out],selected.sum())[idx],**spatial)
    write_csv(handoff/f"CH{ch}_events.csv",
              ["reconstructed_event" if proto else "stage1_event_row","neo_sample","landmark","landmark_sample","shift_samples","final_sample",
               "at_limit","rms_uV","PC1","PC2","PC3","event_id","fit_shift_samples","template_shift_samples"],
              zip(rr,times[rr],names,ref,total_shift,final,hit,after,*scores.T,ids,shift,np.full(n,center_tick/PHASES)))
    folder = root/f"CH{ch}"
    np.savez(folder/"templates.npz",channels=contacts,matching_channels=contacts[selected],fs=fs,
             initial_uV=t0,refitted_uV=updated,offsets_samples=offsets,final_uV=final_template,
             final_offsets_samples=export,template_shift_samples=center_tick/PHASES,center_pooled_sd_uV=sd,
             method=method,stage1_run_id=run_id)
    return status,(ch,len(times),len(rows),int((refs<0).sum()),len(rows)-n-int((refs<0).sum()),
                   n,int(hit.sum()),np.median(before) if n else np.nan,np.median(after) if n else np.nan)


def review_ch64_templates(root,handoff,fs,*,proto=False):
    """Exploratory validation of the high-PC1 region identified in this recording."""
    with np.load(handoff/"CH64_pooled.npz") as z:
        rows=z["reconstructed_event_ids" if proto else "stage1_event_rows"]
        time=z["offsets_samples"]*1000/fs
        contacts=z["channels"]
        wave=z["waveforms_uV"][:,:,(time>=-.4)&(time<=.6)].astype(float)
    with np.load(root/"CH64"/"templates.npz") as z:
        fit_mask=np.isin(contacts,z["matching_channels"])
        fit=wave[:,fit_mask]
    if len(rows)<4:
        return
    train,test=np.array_split(np.random.default_rng(64).permutation(len(rows)),2)
    flat=fit.reshape(len(rows),-1)
    features=np.argsort(-flat[train].var(axis=0),kind="stable")[:100]
    x=flat[:,features]-flat[train][:,features].mean(axis=0)
    axis=np.linalg.svd(x[train],full_matrices=False)[2][0]
    pc=x@axis
    # Orient toward the higher-amplitude CH64 tail independent of SVD sign.
    owner_vpp=np.ptp(wave[:,contacts==64,:][:,0],axis=1)
    if np.dot(pc[train],owner_vpp[train]-owner_vpp[train].mean())<0:
        pc=-pc
    high=pc>400
    if len(np.unique(high[train]))<2:
        return
    common=fit[train].mean(axis=0)
    means=np.stack([wave[train[high[train]==g]].mean(axis=0) for g in (False,True)])
    grouped=means[high[test].astype(int)][:,fit_mask]
    def scaled_error(template):
        energy=np.sum(template**2,axis=(-2,-1))
        cross=np.sum(fit[test]*template,axis=(1,2))
        gain=np.maximum(0,np.divide(cross,energy,out=np.zeros_like(cross),where=energy>0))
        return np.sqrt(np.mean((fit[test]-gain[:,None,None]*template)**2,axis=(1,2)))
    base,group=scaled_error(common),scaled_error(grouped)
    neighbor_vpp=np.ptp(wave[:,contacts==39,:][:,0],axis=1)
    ratio=np.divide(neighbor_vpp,owner_vpp,out=np.full(len(rows),np.nan),where=owner_vpp>0)
    write_csv(root/"CH64"/"heldout_template_comparison.csv",
              ["reconstructed_event" if proto else "stage1_row","training_projected_PC1","high_PC1","CH39_to_CH64_vpp","pooled_rms_uV","group_rms_uV"],
              zip(rows[test],pc[test],high[test],ratio[test],base,group))
    subgroup_template_figure(root,time[(time>=-.4)&(time<=.6)],contacts,means,high[test],ratio[test],base-group)
