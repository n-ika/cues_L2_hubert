### Creates continuum of stimuli manipulated for pitch and VOT
### Provide the baseline, step size (f0 in Hz, VOT in ms), and number of steps for each dimension
### This creates a user-specified contour - parameters and time landmarks are specific to these stim:
###
### Based on textgrid labeled with the following landmarks:
### end_carrier: end of carrier phrase (before target)
### start_voice: beginning of prevoicing
### start_asp: end of prevoicing, start of aspiration
### end_asp: end of aspiration, beginning of vowel
###
### I've put the prevoicing in separate files, labeled in ms (so voicing_20 is a WAV file w/ 20 ms voicing)
###
### This version includes three separate closure durations.
###
### Pitch contour starts at the different continuum points, remains stable for 2/3 of the vowel,
### then falls linearly to 'endf0' through the final 1/3 of the vowel.
###
### Written by Jessamyn Schertz, April 2013

##### USER INPUT #####

filename$ = "pa"
carrier$ = "carrier1"
silence$ = "silence"
stimdir$ = "/Users/jessamyns/Documents/korea/per_eng/"
newdir$ = stimdir$ + "stim/"

## f0 range
f0_baseline = 141
f0_max = 225
f0_num_steps = 7
endf0 = 130

## VOT range
vot_baseline = -0.02
vot_max = 0.04
vot_num_steps = 7

## Closure durations (if n != 3, change # of calls in script below)
cdur1 = 40
cdur2 = 80
cdur3 = 120

#####################

clearinfo
f0_step = (f0_max - f0_baseline)/(f0_num_steps-1)
vot_step = (vot_max - vot_baseline)/(vot_num_steps-1)

carrier = Read from file... 'stimdir$''carrier$'.wav

## create silences to use for closure durations - a rbit of a hack, so might need to change
## creates a separate 30ms of silence (and 20 and 10 to add to prevoicing); 
## the first group of silences represent the desired closure durations MINUS the 30ms
## which will be added later.

silence = Read from file... 'stimdir$''silence$'.wav
silence_1 = Extract part... 0 ('cdur1'*0.001-0.03) rectangular 1.0 no
select 'silence'
silence_2 = Extract part... 0 ('cdur2'*0.001-0.03) rectangular 1.0 no
select 'silence'
silence_3 = Extract part... 0 ('cdur3'*0.001-0.03) rectangular 1.0 no
select 'silence'
#silence_4 = Extract part... 0 ('cdur4'*0.001-0.03) rectangular 1.0 no
select 'silence'
silence_10 = Extract part... 0 0.01 rectangular 1.0 no
select 'silence'
silence_20 = Extract part... 0 0.02 rectangular 1.0 no
select 'silence'
silence_30 = Extract part... 0 0.03 rectangular 1.0 no
voicing_10 = Read from file... 'stimdir$'voicing_10.wav
voicing_20 = Read from file... 'stimdir$'voicing_20.wav
voicing_30 = Read from file... 'stimdir$'voicing_30.wav

sound = Read from file... 'stimdir$'take2.wav
tg = Read from file... 'stimdir$'take2.TextGrid
num = Get number of points... 1
for point from 1 to 1
	select 'tg'
	label$ = Get label of point... 1 point
	if label$ == "start_asp"
		oldstart = Get time of point... 1 point
		start = Get time of point... 1 point
		end_asp = Get time of point... 1 point+1
		asp_dur = end_asp
		end = Get time of point... 1 point+2
		vdur = end-end_asp
		select 'sound'
		subsound = Extract part... start end rectangular 1.0 no
		end_asp = end_asp-start
		asp_dur = end_asp
		end = end-start
		start = 0
		call modify_pitch
		select 'subsound'
		Remove
	endif
endfor
select all
Remove

procedure modify_pitch
	for i from 0 to (f0_num_steps-1)
		select 'subsound'
		manip = To Manipulation... 0.01 75 500
		pitchtier = Create PitchTier... anon 0 end
		startpitch = round(f0_baseline + i*f0_step)
		Add point... end_asp startpitch
		Add point... vdur*(2/3) startpitch
		Add point... end endf0
		plus 'manip'
		Replace pitch tier
		select 'manip'
		newpitch = Get resynthesis (overlap-add)
		call modify_vot
		select 'manip'
		plus 'pitchtier'
		plus 'newpitch'
		Remove
	endfor
	select all
	minus 'embedded'
endproc

procedure modify_vot
	for j from 0 to (vot_num_steps-1)
		select 'newpitch'
		manip_dur = To Manipulation... 0.01 75 500
		vot = vot_baseline + j*vot_step
		if vot < 0
			asp = 0
		else
			asp = vot
		endif
		newdur = end - (asp_dur-asp)
		durtier = Create DurationTier... anon 0 newdur
		Add point... 0 1
		Add point... 0.0000001 asp/asp_dur
		Add point... asp_dur asp/asp_dur
		Add point... (end_asp+0.000001) 1
		plus 'manip_dur'
		Replace duration tier
		select 'manip_dur'
		newdur = Get resynthesis (overlap-add)
		vot = vot*1000
		vot = round(vot)
		if vot == 0
			vot$ = "000"
		elif vot < 0
			vot$ = "'vot'"
		else
			vot$ = "0" + "'vot'"
		endif
		startpitch$ = "'startpitch'"
		cdur = 'cdur1'
		silence_c = 'silence_1'
		call embed
		cdur = 'cdur2'
		silence_c = 'silence_2'
		call embed
		cdur = 'cdur3'
		silence_c = 'silence_3'
		call embed
#		cdur = 'cdur4'
#		silence_c = 'silence_4'
#		call embed
		select 'manip_dur'
		plus 'durtier'
		plus 'newdur'
#		plus 'embedded'
		Remove
	endfor
endproc

procedure embed
	select 'carrier'
	plus 'silence_c'
	if vot == -30
		plus 'voicing_30'
	elsif vot == -20
		plus 'silence_10'
		plus 'voicing_20'
	elsif vot == -10
		plus 'silence_20'
		plus 'voicing_10'
	else
		plus 'silence_30'
	endif
	plus 'newdur'
	embedded = Concatenate
	if cdur < 100
		cdur$ = "0" + "'cdur'"
	else
		cdur$ = "'cdur'"
	endif
	newfilename$ = filename$ + "_" + vot$ + "_" + startpitch$ + "_" + cdur$
	select 'embedded'
	Rename... 'oldstart'
	Scale intensity... 64
	Save as WAV file... 'newdir$''newfilename$'.wav
endproc

procedure ramp
	end = Get end time
	rampdur = 0.05
	startRamp = end-rampdur
	Formula... if x > (startRamp)
		...then self * cos((x-startRamp)/'rampdur' * pi/2)
		...else self endif
	Save as WAV file... 'new_dir$''file$'.wav
endproc
