# Sample outputs (verbatim from the notebook)

One sampled output per prompt. No seed was fixed, so a rerun gives different text. Outputs that stop mid-sentence hit the token limit.

## Condition 1: base GPT-2

**Prompt:** Hi, just wanted to follow up on the report from last week. Any update?

```text
My reply is below.

In the past year, I've been working hard on a new blog, and in my experience, there seems to be a general consensus about the quality of articles. The quality of articles is very important for both the readership and the readership's experience. You should read the article if you are interested in learning more about the topic. I would also
```

**Prompt:** Dear Mr. Johnson, I am writing to inquire about the status of our contract renewal.

```text
<reply|>

<reply|>

<reply|>

<reply|>

<reply|>

<reply|>

<reply|>

<reply|>

<reply|>

<reply|>

<reply|>

<reply|>

<reply|>
```

**Prompt:** Hey, are you free for lunch tomorrow? Let me know!

```text
Lunar Starry Night [ edit ]

[[Enter the library.]]

Nina [ edit ]

[Saw a stack of books over the library. They are large. A book stands on top of it.]

Luna [ edit ]

[Luna walks into the room.]

Luna: Hey, do you want to see
```

## Condition 2: full AESLC

**Prompt:** Hi, just wanted to follow up on the report from last week. Any update?

```text
Currency Control: The Dow Jones Industrial Average has lost about 4.4% since October 2001.
The S&P 500 closed up 1.56% in its weakest start since October 2001.
The Nasdaq has lost about 11% of its volume since October 2001.
The Dow Jones Industrial Average has lost about 5%.
The S&P-EX Index lost just under 3%.
The Dow Jones Industrial Average has lost about 15%, or 4%, since October 2001.
The
```

**Prompt:** Dear Mr. Johnson, I am writing to inquire about the status of our contract renewal.

```text
We are pleased to announce that we have renewed our contract with DWR effective immediately.
The contract has been renewed by the Enron Corporation.
Specifically, we are renewing the following contracts with DWR:
```

**Prompt:** Hey, are you free for lunch tomorrow? Let me know!

```text
I am a bit sleepy. I need to talk to you about a little something today. If you can bring me a drink, I would like to try and get some sleep.
I have to talk to you about my time in Iraq.
I have to talk to you about the Enron  organization.
I have had a few meetings with the Enron  managers.
I know that they are upset about how we used to  manage.
If you find a way to
```

## Condition 3: full AESLC + repetition penalty 1.3

**Prompt:** Hi, just wanted to follow up on the report from last week. Any update?

```text
Rebecca Smith-Reed et al (Janet Kearney) -  Dear Julie: We are pleased that you and I were able find work opportunities at Enron this summer so we can pursue our MBA!
At a minimum, it is important for us both "to get good answers"
```

**Prompt:** Dear Mr. Johnson, I am writing to inquire about the status of our contract renewal.

```text
Loan Agreement - FERC Refund
```

**Prompt:** Hey, are you free for lunch tomorrow? Let me know!

```text
Happy New Year!!  1:30-3pm (1/31) Lunch is provided.
Also, at this time of year there are no plans to bring Enron's corporate holiday cards or merchandise into the event at EGS.
```

## Condition 4: filtered AESLC + repetition penalty 1.3

**Prompt:** Hi, just wanted to follow up on the report from last week. Any update?

```text
New York City
```

**Prompt:** Dear Mr. Johnson, I am writing to inquire about the status of our contract renewal.

```text
Revised Contracts
```

**Prompt:** Hey, are you free for lunch tomorrow? Let me know!

```text
Happy Thanksgiving--and Happy New Year!!!
```
